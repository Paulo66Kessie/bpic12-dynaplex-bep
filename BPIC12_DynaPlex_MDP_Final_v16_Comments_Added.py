
"""
BPIC'12 DynaPlex MDP - v16 combined BEP workflow
=================================================

Run modes
---------
No arguments / --mode dynaplex:
    Original v12 DynaPlex workflow, including validation, revised Random,
    FIFO, matching SPT, Historical Weighted, and optional PPO training.
--mode paired:
    Six-policy comparison (Old Random, Old SPT, Revised Random,
    Matching SPT, FIFO, Historical Weighted) with matching inputs
    across policies, plus heteroscedastic
    LMM, Holm-adjusted contrasts and paired t-test sensitivity analysis.
    Change BASELINE_SEEDS under RUN CONTROL to set the paired replications.
    Use --replications 3 for a one-off smoke test without editing the file.
    By default, print LMM and paired t-tests for completed cases and mean
    completed-case cycle time. Results and plots are saved per outcome.
--mode both:
    Run the v12 workflow and the paired experiment separately, sharing
    calibrated parameters but not mixing their seeds or output tables.

Paired mode uses the DynaPlex Engine and the same registered BPIC12TaskAssignmentMDP
as the original workflow. Each seed has a fixed input tape reused by all six policies.
SciPy and Matplotlib analyze and plot the resulting KPI rows; they do not simulate.
PPO stays off unless --ppo or RUN_PPO=True. The paired study uses the original
DynaPlex SPTPolicy, which reconstructs the residual batch after each assignment.

Purpose
-------
This file combines:
1. BPIC'12 data cleaning and parameter extraction,
2. a DynaPlex MDP with AWAIT_EVENT / AWAIT_ACTION / FINAL states,
3. Random, FIFO, SPT and HISTORICAL_WEIGHTED policies,
4. a PPO training entry point,
5. KPI reporting with mean ± standard deviation across seeds for cycle time, utilization, throughput and completions.

The MDP follows the DynaPlex separation used in the airplane tutorial:
- modify_state_with_action(): 
controllable resource-task assignments which means assigning a resource to an activity required by a waiting case.
- modify_state_with_event(): 
advances the environment by one 15-minute step by updating resource availability,
sampling service times for newly assigned work from the historical activity-level distribution,
moving cases through their historical traces, generating new case arrivals,
assigning traces to new cases, updating KPIs/costs, and checking the 1-week horizon.

Important modelling choice
--------------------------
The action space is encoded as (activity, resource), not (case, resource).
When an activity-resource action is selected, the environment assigns the OLDEST
waiting case that currently requires that activity. This keeps the action space
small enough because we don't have to separate action for every individual 
case-resource combination for PPO while still allowing the policy to choose 
which activity and which resource should be matched.

Time is discretized into 15-minute steps. This is a compromise: BPIC'12 contains
many processing times of only a few minutes, so one-hour steps would be too coarse.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
import warnings
from time import perf_counter
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Final

import numpy as np
from numpy.typing import NDArray

# DynaPlex architecture used in this file:
#
#   historical BPIC'12
#        -> cleaning + parameter extraction
#        -> fixed MDP environment
#        -> AWAIT_EVENT: arrivals/completions/randomness
#        -> AWAIT_ACTION: resource-task assignment decisions
#        -> Random / FIFO / SPT / calibration policies / PPO
#        -> cycle time, utilization, throughput and other KPIs
#
# The environment is common to all policies. Only the assignment rule changes.

# =============================================================================
# CONFIGURATION
# =============================================================================
#
# The constants below define the modelling assumptions that should be easy to find
# and defend in the BEP. Keeping them together makes it clear which values are:
# - directly data-derived,
# - modelling choices,
# - or technical choices needed for the DynaPlex implementation.

CSV_FILE = "financial_log.csv"

ACTIVITIES = [
    "W_Afhandelen leads",
    "W_Beoordelen fraude",
    "W_Completeren aanvraag",
    "W_Nabellen incomplete dossiers",
    "W_Nabellen offertes",
    "W_Valideren aanvraag",
]
N_ACTIVITIES = len(ACTIVITIES)

ACTIVITY_SHORT = [
    "Handle Leads",
    "Assess Fraud",
    "Complete Application",
    "Follow Up Incomplete",
    "Follow Up Offers",
    "Validate Application",
]

# Resource/activity feasibility:
# A resource is allowed to perform an activity only if that exact pair was observed
# STARTing at least twice in BPIC'12.
#
# Example:
#   Resource 10913 STARTed Validate Application 25 times -> feasible.
#   Resource 10913 STARTed Assess Fraud 0 times       -> not feasible.
#
# This means Random/FIFO/SPT/PPO may choose DIFFERENT feasible workers, but none of
# them may invent a completely unsupported resource-activity combination.
FEASIBILITY_MIN_COUNT = 2

# Pair-specific resource capability:
# Feasibility and speed reliability are deliberately separated.
#
# A pair may be considered feasible after 2 START observations, but 2 observations
# are too weak to estimate a stable worker-specific processing time. Therefore:
# - >= 2 START observations  -> the assignment is allowed;
# - >= 10 reliable same-resource START->COMPLETE observations
#                           -> use a resource-specific expected processing time;
# - otherwise              -> fall back to the activity-level median.
RELIABLE_SERVICE_MIN_COUNT = 10

# Discrete MDP time resolution.
# DynaPlex advances the system in fixed time steps in this implementation.
# A 15-minute step is used because many BPIC'12 W tasks have median processing
# times of only a few minutes; one-hour steps would be too coarse.
STEP_MINUTES = 15
STEPS_PER_HOUR = 60 // STEP_MINUTES
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
STEPS_PER_WEEK = 7 * STEPS_PER_DAY

# Strict one-week experiment horizon.
#
# The simulation accepts arrivals and processes work for exactly 7 simulated days:
#
#     1 week * 7 days * 24 hours * 4 fifteen-minute steps = 672 steps
#
# There is intentionally NO drain period after week 1.  At step 672 the episode
# stops even if some cases are still waiting or processing.
#
# Consequence for reporting:
# - throughput, utilization and end-of-horizon queue/workload are true one-week KPIs;
# - average cycle time is the average for cases COMPLETED within the one week;
# - unfinished_cases must therefore be reported alongside cycle time.
ARRIVAL_HORIZON_STEPS = 1 * STEPS_PER_WEEK
MAX_EPISODE_STEPS = ARRIVAL_HORIZON_STEPS

# Fixed-size state arrays are easier for DynaPlex/PPO than dynamic Python lists.
# This is comfortably above the ~2300 arrivals seen in the earlier one-week runs.
MAX_CASES = 3500

# Historical process cleaning.
# The first/last 14 observed days are not used to estimate normal arrival intensity
# because the dataset observation window can make those edges artificially quiet.
ARRIVAL_EDGE_DAYS_TO_DROP = 14

# Historical cleaned traces are capped only as a safety guard against pathological
# loops. Normal BPIC'12 traces are much shorter.
MAX_TRACE_LENGTH = 20

# Generate several possible weekly calendars before the MDP starts.
# At the beginning of each episode, one calendar scenario is sampled.
#
# Why scenarios?
# Historical START events give probabilities, not an exact employee schedule.
# We therefore precompute several plausible weekly availability calendars and let
# each trajectory use one of them.
N_CALENDAR_SCENARIOS = 32

# If a worker is observed STARTing work at Tuesday 10:00, that is also treated as
# evidence of activity around 08:00-12:00. This avoids an unrealistically sharp
# "available at 10:00 but impossible at 11:00" interpretation.
CALENDAR_SMOOTHING_RADIUS_HOURS = 2

# A missing START in one historical hour does not prove that the worker was
# unavailable. The worker may have been idle, already busy, or simply not assigned
# a new task. Therefore every historically assignable resource receives a small
# minimum chance of being available in every hour.
#
# Example:
# historical availability estimate = 0.00 -> simulation uses 0.05
# historical availability estimate = 0.40 -> simulation keeps 0.40
MIN_AVAILABILITY_PROB = 0.05
# Interpretation:
#   historical availability estimate = 0.00 -> use 0.05
#   historical availability estimate = 0.40 -> keep 0.40
#
# The floor does NOT create new workers. It only affects resources already selected
# as historically assignable. Absence of a START is not proof of absence from work.

# Long wall-clock service observations can be extreme. We preserve a long tail,
# but cap one task at 7 days in the discrete MDP to keep the event distribution
# finite and numerically manageable.
MAX_SERVICE_STEPS = 7 * STEPS_PER_DAY

# Outputs created by the cleaning stage for auditability.
CLEAN_RESOURCE_EVENTS_CSV = "bpic12_clean_resource_events.csv"
CLEAN_TRACES_CSV = "bpic12_clean_traces.csv"


# -----------------------------------------------------------------------------
# RUN CONTROL
# -----------------------------------------------------------------------------
# These switches let you keep policy code in the file without re-running every
# policy each time.
#
# You already evaluated Random/FIFO/SPT/HISTORICAL_WEIGHTED, so you can set
# RUN_BASELINE_POLICIES = False while focusing on PPO.
RUN_BASELINE_POLICIES = True

# The single default seed setting for the paired study and the original
# DynaPlex baseline workflow. Python excludes the stop value.
# range(42, 142) = 100 replications; range(42, 45) = 3 for a quick check.
# In paired mode, all six policies share the scenario associated with each seed.
BASELINE_SEEDS = range(42, 142)

# Outcomes for the LMM and paired t-tests (the KPI summary still shows all KPIs).
# "completed" is the number of cases finished within the one-week horizon.
# "cycle_time_h" is mean arrival-to-completion time for completed cases only.
PAIRED_ANALYSIS_METRICS = ("completed", "cycle_time_h")

# PPO is included but intentionally not started automatically.
# Change this to True when you want to train PPO.
RUN_PPO = False

# -----------------------------------------------------------------------------
# DynaPlex validation mode
# -----------------------------------------------------------------------------
# Keep this True while fixing compiler compatibility. It makes validation faster
# without changing the actual one-week simulation model or policy logic.
#
# True  -> check_mdp: 2 seeds / 64 periods; rehearse: 2 trajectories
# False -> check_mdp: 8 seeds / 256 periods; rehearse: 4 trajectories
#
# Once rehearsal passes, set this to False for the more thorough final validation.
QUICK_DYNAPLEX_CHECKS = True


# =============================================================================
# CLEANING AND PARAMETER EXTRACTION
# =============================================================================

@dataclass
class RawEvent:
    # One row from the event log after parsing. START and COMPLETE are lifecycle records;
    # neither alone represents an entire case.
    case_id: str
    activity: str
    lifecycle: str
    timestamp: datetime
    resource: str | None


@dataclass
class PreparedData:
    # Common calibrated inputs. Both workflows use this object so they share resource
    # eligibility, historical routes and processing-time estimates.
    resources: list[str]
    traces: list[tuple[int, ...]]
    trace_counts: list[int]
    feasible: NDArray[np.int64]                  # shape: activity x resource
    expected_service_steps: NDArray[np.int64]    # shape: activity x resource
    historical_resource_shares: NDArray[np.float64]
    resource_hour_probability: NDArray[np.float64]  # 168 x resource
    arrival_count_probs: list[float]
    service_step_probs: list[list[float]]
    cleaning_summary: dict[str, int]


def parse_timestamp(value: str) -> datetime:
    # Convert the CSV timestamp before sorting events or computing elapsed minutes; retain the
    # timestamp semantics supplied by the log.
    return datetime.fromisoformat(value)


def clean_resource(value: str | None) -> str | None:
    """
    Normalize resource IDs before any worker-specific analysis.

    Missing IDs are returned as None. We do NOT create a resource called "UNKNOWN".
    Doing so would incorrectly merge many unrelated missing observations into one
    artificial worker and would distort feasibility, utilization and resource shares.
    """
    if value is None:
        return None
    value = str(value).strip()
    if value == "" or value.lower() in {"nan", "none"}:
        return None
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return value


def is_assignable_resource(resource: str | None) -> bool:
    """
    The first MDP uses identifiable 5-digit workers only.

    The 3-digit BPIC'12 resource is not treated as an assignable worker because it
    has no normal W START pattern. Missing IDs are also excluded because the worker
    identity is unknown.
    """
    return resource is not None and resource.isdigit() and len(resource) == 5


def quantize_minutes_to_steps(minutes: float) -> int:
    # Convert continuous durations to 15-minute simulation ticks. Round up so a job does not
    # finish before its observed duration, then apply the model bounds.
    return max(1, min(MAX_SERVICE_STEPS, int(math.ceil(minutes / STEP_MINUTES))))


def normalize_probabilities(weights: list[float]) -> list[float]:
    # Turn observed frequencies or weights into probabilities. Equal weights are the existing
    # fallback when the vector has no positive total.
    total = sum(weights)
    if total <= 0:
        return [1.0 / len(weights)] * len(weights)
    return [w / total for w in weights]


def load_raw_log(path: str) -> list[RawEvent]:
    # Read only the fields needed for process mining. Sort by case and timestamp so routes and
    # START-to-COMPLETE durations can be reconstructed.
    events: list[RawEvent] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = row.get("time:timestamp", "")
            if not ts:
                continue
            events.append(
                RawEvent(
                    case_id=str(row["case:concept:name"]),
                    activity=str(row["concept:name"]),
                    lifecycle=str(row["lifecycle:transition"]).upper(),
                    timestamp=parse_timestamp(ts),
                    resource=clean_resource(row.get("org:resource")),
                )
            )
    events.sort(key=lambda e: (e.case_id, e.timestamp))
    return events


def prepare_bpic12_data(
    path: str, *, seed: int = 42, audit_dir: Path = Path(".")
) -> PreparedData:
    """
    Clean BPIC'12 first, then derive the parameters used by the DynaPlex MDP.

    Two views are intentionally kept:

    1. Process view
       Keeps valid activity/timestamp information even when resource is missing.
       These rows can still tell us:
       - which activity happened,
       - when it happened,
       - where it appears in the case sequence,
       - and sometimes contribute to activity-level timing.

    2. Resource-specific view
       Keeps only identifiable 5-digit resources when the model must know WHICH
       worker can perform an activity.

    Important distinction:
        missing resource != missing event

    A missing resource row is not deleted from every analysis. It is excluded only
    from worker-specific parts such as feasibility, capability, calendar,
    utilization and assignment-share comparisons.

    Treating all blanks as one worker called "UNKNOWN" would be wrong because many
    unrelated missing observations would be merged into one artificial resource.
    """
    raw = load_raw_log(path)
    by_case: dict[str, list[RawEvent]] = defaultdict(list)
    for e in raw:
        by_case[e.case_id].append(e)

    # -------------------------------------------------------------------------
    # A. Historical case arrivals
    # -------------------------------------------------------------------------
    # Use the first event of the complete case (A/O/W included) as case arrival.
    #
    # Even though the MDP only assigns W activities, the first observed event of the
    # whole financial application is the best available historical proxy for when
    # the case entered the process.
    first_case_time = {
        case_id: min(e.timestamp for e in events)
        for case_id, events in by_case.items()
    }

    first_day = min(first_case_time.values()).date()
    last_day = max(first_case_time.values()).date()
    central_start = first_day + timedelta(days=ARRIVAL_EDGE_DAYS_TO_DROP)
    central_end = last_day - timedelta(days=ARRIVAL_EDGE_DAYS_TO_DROP)

    # Count arrivals in 15-minute bins.
    #
    # Example observations over many historical 15-minute slots might be:
    #   0 arrivals: 70% of slots
    #   1 arrival : 25%
    #   2 arrivals:  5%
    #
    # These frequencies become a DiscreteDist/AliasSampler used in AWAIT_EVENT.
    bin_counts: Counter = Counter()
    day = central_start
    while day <= central_end:
        for slot in range(STEPS_PER_DAY):
            bin_counts[(day, slot)] = 0
        day += timedelta(days=1)

    for ts in first_case_time.values():
        d = ts.date()
        if central_start <= d <= central_end:
            slot = (ts.hour * 60 + ts.minute) // STEP_MINUTES
            bin_counts[(d, slot)] += 1

    arrival_observations = list(bin_counts.values())
    max_arrivals = max(arrival_observations) if arrival_observations else 1
    arrival_freq = Counter(arrival_observations)
    arrival_count_probs = normalize_probabilities(
        [float(arrival_freq[i]) for i in range(max_arrivals + 1)]
    )

    # -------------------------------------------------------------------------
    # B. Clean W traces: collapse immediate duplicate COMPLETE activities
    # -------------------------------------------------------------------------
    # This removes immediate duplicate COMPLETE labels while preserving real-looking
    # rework patterns.
    #
    # Example:
    #   Validate -> Validate -> Validate -> Offers
    # becomes:
    #   Validate -> Offers
    #
    # But:
    #   Validate -> Incomplete -> Validate
    # is kept, because the return to Validate may represent genuine rework.
    trace_counter: Counter = Counter()

    for events in by_case.values():
        completed_w = [
            e for e in events
            if e.activity in ACTIVITIES and e.lifecycle == "COMPLETE"
        ]
        completed_w.sort(key=lambda e: e.timestamp)

        cleaned: list[str] = []
        for e in completed_w:
            if not cleaned or cleaned[-1] != e.activity:
                cleaned.append(e.activity)

        if cleaned:
            cleaned = cleaned[:MAX_TRACE_LENGTH]
            trace_counter[tuple(cleaned)] += 1

    activity_to_idx = {a: i for i, a in enumerate(ACTIVITIES)}
    traces: list[tuple[int, ...]] = []
    trace_counts: list[int] = []

    for trace, count in trace_counter.items():
        traces.append(tuple(activity_to_idx[a] for a in trace))
        trace_counts.append(int(count))

    # -------------------------------------------------------------------------
    # C. Resource cleaning and feasibility from known W START assignments
    # -------------------------------------------------------------------------
    eligibility: Counter = Counter()
    starts_by_resource_hour: Counter = Counter()
    observed_weeks: set[tuple[int, int]] = set()

    missing_w_resource_rows = 0
    known_w_resource_rows = 0

    for e in raw:
        if e.activity not in ACTIVITIES:
            continue

        if e.resource is None:
            missing_w_resource_rows += 1
        else:
            known_w_resource_rows += 1

        if e.lifecycle == "START" and is_assignable_resource(e.resource):
            eligibility[(e.activity, e.resource)] += 1
            iso = e.timestamp.isocalendar()
            week = (iso.year, iso.week)
            hour = e.timestamp.weekday() * 24 + e.timestamp.hour
            observed_weeks.add(week)

            # Mild smoothing: an observed START is treated as evidence that the worker
            # was active around this hour, not only in the exact 60-minute bucket.
            for offset in range(
                -CALENDAR_SMOOTHING_RADIUS_HOURS,
                CALENDAR_SMOOTHING_RADIUS_HOURS + 1,
            ):
                starts_by_resource_hour[(week, (hour + offset) % 168, e.resource)] = 1

    feasible_pairs = {
        pair for pair, count in eligibility.items()
        if count >= FEASIBILITY_MIN_COUNT
    }

    resources = sorted({r for _, r in feasible_pairs})
    resource_to_idx = {r: i for i, r in enumerate(resources)}
    R = len(resources)

    feasible = np.zeros((N_ACTIVITIES, R), dtype=np.int64)
    historical_resource_shares = np.zeros((N_ACTIVITIES, R), dtype=np.float64)

    for a_idx, activity in enumerate(ACTIVITIES):
        total = sum(
            eligibility[(activity, r)]
            for r in resources
            if (activity, r) in feasible_pairs
        )
        for r_idx, resource in enumerate(resources):
            if (activity, resource) in feasible_pairs:
                feasible[a_idx, r_idx] = 1
                if total > 0:
                    historical_resource_shares[a_idx, r_idx] = (
                        eligibility[(activity, resource)] / total
                    )

    # -------------------------------------------------------------------------
    # D. Processing-time cleaning
    # -------------------------------------------------------------------------
    # START is paired with the next unused COMPLETE within the same case/activity.
    #
    # "Next unused" matters because repeated activities can contain several START and
    # COMPLETE records. A COMPLETE used for one task cannot be reused for another.
    # Activity-level durations may still be used when worker identity is missing.
    # Resource-specific durations require the SAME known 5-digit resource on both
    # START and COMPLETE.
    #
    # Example:
    #   START by 10913, COMPLETE by 10913 -> can support 10913's capability estimate.
    #   START by 10913, COMPLETE missing  -> activity-level timing only.
    #   START by 10913, COMPLETE by 10914 -> do not attribute duration to one worker.
    service_by_activity: dict[int, list[int]] = defaultdict(list)
    service_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)

    for events in by_case.values():
        by_activity: dict[str, list[RawEvent]] = defaultdict(list)
        for e in events:
            if e.activity in ACTIVITIES:
                by_activity[e.activity].append(e)

        for activity, group in by_activity.items():
            group.sort(key=lambda e: e.timestamp)
            starts = [e for e in group if e.lifecycle == "START"]
            completes = [e for e in group if e.lifecycle == "COMPLETE"]

            j = 0
            for start in starts:
                while j < len(completes) and completes[j].timestamp < start.timestamp:
                    j += 1
                if j >= len(completes):
                    break
                complete = completes[j]
                j += 1

                minutes = (complete.timestamp - start.timestamp).total_seconds() / 60.0
                if minutes < 0:
                    continue

                a_idx = activity_to_idx[activity]
                steps = quantize_minutes_to_steps(minutes)
                service_by_activity[a_idx].append(steps)

                if (
                    start.resource is not None
                    and start.resource == complete.resource
                    and start.resource in resource_to_idx
                ):
                    r_idx = resource_to_idx[start.resource]
                    service_by_pair[(a_idx, r_idx)].append(steps)

    # Empirical activity-level service distributions for AliasSampler.
    service_step_probs: list[list[float]] = []
    activity_median_steps: list[int] = []

    for a_idx in range(N_ACTIVITIES):
        values = service_by_activity[a_idx] or [1]
        activity_median_steps.append(max(1, int(round(median(values)))))
        freq = Counter(values)
        max_step = max(freq)
        weights = [0.0] * (max_step + 1)
        for step, count in freq.items():
            weights[step] = float(count)
        service_step_probs.append(normalize_probabilities(weights))

    # Expected pair duration used by SPT and to scale sampled service times.
    #
    # This is where "resource capability" enters the model. Two resources may both
    # be feasible for Validate Application, but if one historically completes it
    # faster, SPT can prefer that resource when both are available.
    expected_service_steps = np.zeros((N_ACTIVITIES, R), dtype=np.int64)

    for a_idx in range(N_ACTIVITIES):
        for r_idx in range(R):
            pair_values = service_by_pair.get((a_idx, r_idx), [])
            if len(pair_values) >= RELIABLE_SERVICE_MIN_COUNT:
                expected_service_steps[a_idx, r_idx] = max(
                    1, int(round(median(pair_values)))
                )
            else:
                expected_service_steps[a_idx, r_idx] = activity_median_steps[a_idx]

    # -------------------------------------------------------------------------
    # E. Historical probabilistic resource calendar
    # -------------------------------------------------------------------------
    n_weeks = max(1, len(observed_weeks))
    resource_hour_probability = np.zeros((168, R), dtype=np.float64)

    for h in range(168):
        for r_idx, resource in enumerate(resources):
            active_weeks = sum(
                starts_by_resource_hour[(week, h, resource)]
                for week in observed_weeks
            )

            historical_probability = active_weeks / n_weeks

            # IMPORTANT:
            # No observed START in this exact hour is not proof that the worker
            # was unavailable. We therefore keep a small availability floor.
            # Only historically assignable resources are in `resources`, so this
            # does NOT create new or unknown workers.
            resource_hour_probability[h, r_idx] = max(
                MIN_AVAILABILITY_PROB,
                historical_probability,
            )

    # -------------------------------------------------------------------------
    # F. Save cleaned audit files
    # -------------------------------------------------------------------------
    # Resource-specific cleaned view: missing/non-worker IDs are removed because the
    # MDP cannot assign work to a worker whose identity is unknown.
    with open(audit_dir / CLEAN_RESOURCE_EVENTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "activity", "lifecycle", "timestamp", "resource"])
        for e in raw:
            if (
                e.activity in ACTIVITIES
                and is_assignable_resource(e.resource)
            ):
                writer.writerow([
                    e.case_id,
                    e.activity,
                    e.lifecycle,
                    e.timestamp.isoformat(),
                    e.resource,
                ])

    with open(audit_dir / CLEAN_TRACES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trace", "historical_frequency"])
        for trace, count in trace_counter.most_common():
            writer.writerow([" -> ".join(trace), count])

    cleaning_summary = {
        "raw_events": len(raw),
        "cases": len(by_case),
        "unique_clean_traces": len(trace_counter),
        "assignable_resources": len(resources),
        "missing_w_resource_rows": missing_w_resource_rows,
        "known_w_resource_rows": known_w_resource_rows,
        "feasible_pairs": len(feasible_pairs),
    }

    return PreparedData(
        resources=resources,
        traces=traces,
        trace_counts=trace_counts,
        feasible=feasible,
        expected_service_steps=expected_service_steps,
        historical_resource_shares=historical_resource_shares,
        resource_hour_probability=resource_hour_probability,
        arrival_count_probs=arrival_count_probs,
        service_step_probs=service_step_probs,
        cleaning_summary=cleaning_summary,
    )


def make_calendar_scenarios(
    probabilities: NDArray[np.float64],
    *,
    n_scenarios: int = N_CALENDAR_SCENARIOS,
    seed: int = 42,
) -> NDArray[np.int64]:
    """
    Precompute plausible weekly resource calendars from historical probabilities.

    Suppose resource A has probability 0.80 of being active Monday 10:00.
    In one scenario A may be available at that hour; in another it may not be.

    The result has shape:
        [scenario, hour-of-week, resource]

    and contains only 0/1 values:
        1 = available
        0 = unavailable

    At the start of each DynaPlex trajectory, one whole calendar scenario is sampled.
    This makes resource availability stochastic while keeping the runtime MDP simple.
    """
    rng = np.random.default_rng(seed)
    H, R = probabilities.shape
    scenarios = np.zeros((n_scenarios, H, R), dtype=np.int64)
    for s in range(n_scenarios):
        scenarios[s] = (rng.random((H, R)) < probabilities).astype(np.int64)
    return scenarios



# =============================================================================
# PAIRED EXPERIMENT: COMMON INPUTS AND DISPATCH POLICIES
# =============================================================================

# Append new policies so the original four keep their existing private RNG keys.
PAIRED_POLICIES = (
    "Old_Random (v9)", "Old_SPT (v9)", "Revised_Random (v12)",
    "Matching_SPT (v12)", "FIFO", "HISTORICAL_WEIGHTED",
)
FIFO_ID = PAIRED_POLICIES.index("FIFO")
HISTORICAL_WEIGHTED_ID = PAIRED_POLICIES.index("HISTORICAL_WEIGHTED")
PAIRED_CONTRAST_COUNT = math.comb(len(PAIRED_POLICIES), 2)
PAIRED_METRICS = {
    "observed_time_h": "Observed time (h/admitted case)",
    "cycle_time_h": "Completed-case cycle time (h)",
    "throughput_per_day": "Throughput (completed cases/day)",
    "utilization_pct": "Scheduled-resource utilization (%)",
    "completed": "Completed (cases)",
    "unfinished": "Unfinished at horizon (cases)",
    "rejected": "Capacity-rejected (cases)",
    "task_wait_h": "Wait to assignment (h/started task)",
}


@dataclass(frozen=True)
class PairedScenario:
    # The complete input tape for one replication. Store offered arrivals and route IDs, rather
    # than only admitted cases, so the tape is independent of dispatch decisions and capacity
    # rejections.
    seed: int
    calendar_id: int
    # arrivals[t]: cumulative offered case IDs present after event t.
    offsets: np.ndarray
    trace_ids: np.ndarray
    service_u: np.ndarray
    digest: str


@dataclass
class PairedModel:
    # Python-side scenario factory, not a simulator. It prepares exogenous data for the native
    # DynaPlex model before compilation.
    data: PreparedData

    def __post_init__(self):
        # Precompute activity service distributions and worker scaling once for all seeds. The
        # CDF converts shared random quantiles into baseline durations; the scaling determines
        # realized worker-specific durations.
        d = self.data
        self.r = len(d.resources)
        self.feasible = np.asarray(d.feasible, dtype=bool)
        self.costs = np.asarray(d.expected_service_steps, dtype=np.int64)
        self.traces = [tuple(map(int, x[:MAX_TRACE_LENGTH])) for x in d.traces]
        self.length = max(map(len, self.traces))
        if self.r < 1 or any(not x for x in self.traces):
            raise ValueError("The simulation requires resources and nonempty routes.")
        self.calendars = make_calendar_scenarios(d.resource_hour_probability)
        self.base_cdf = [np.cumsum(normalize_probabilities(p)) for p in d.service_step_probs]
        for cdf in self.base_cdf:
            cdf[-1] = 1.0
        # Same reference and scaling as sample_service_steps() in v9/v12.
        # Precompute the result of scaling each possible activity-level draw.
        self.scaled = []
        for a, cdf in enumerate(self.base_cdf):
            scores = self.costs[a, self.feasible[a]]
            reference = max(1, int(scores.sum()) // len(scores)) if len(scores) else 1
            base = np.arange(len(cdf), dtype=float)[:, None]
            self.scaled.append(np.clip(np.rint(base * self.costs[a] / reference),
                                       1, MAX_SERVICE_STEPS).astype(np.int64))

    def tape(self, seed: int, horizon: int) -> PairedScenario:
        # One seed defines one block. Separate streams prevent a change in the
        # service or dispatch call sequence from moving arrivals or case routes.
        # Generate one policy-independent scenario. Four independent random streams handle
        # calendar selection, arrival counts, routes and task-level service quantiles.
        cal_rng, arr_rng, route_rng, svc_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence([seed, 91812]).spawn(4)
        ]
        calendar_id = int(cal_rng.integers(len(self.calendars)))
        p = normalize_probabilities(self.data.arrival_count_probs)
        counts = arr_rng.choice(len(p), p=p, size=horizon)
        offsets = np.r_[0, np.cumsum(counts)]
        n = int(offsets[-1])
        routes = route_rng.choice(len(self.traces), size=n,
                                  p=normalize_probabilities(self.data.trace_counts))
        # Index by offered-case ID and trace position; IDs are never recycled.
        # All policies share the base quantile for the same task occurrence.
        # Actual duration can differ because the assigned resource can differ.
        quantiles = svc_rng.random((n, self.length))
        h = hashlib.sha256()
        for x in (self.calendars[calendar_id], offsets, routes, quantiles):
            h.update(np.asarray(x).tobytes())
        for x in (offsets, routes, quantiles):
            x.flags.writeable = False
        return PairedScenario(seed, calendar_id, offsets, routes, quantiles, h.hexdigest())


def demo_data(name: str) -> PreparedData:
    """Controlled two-resource scenarios. Synthetic, never BPIC'12 evidence."""
    feasibility = np.zeros((N_ACTIVITIES, 2), dtype=int)
    feasibility[:2] = 1
    scores = np.ones_like(feasibility)
    scores[:2] = [[2, 3], [3, 10]] if name != "homogeneous" else [[2, 2], [6, 6]]
    arr = {"light": [.92, .08], "steady": [.55, .45],
           "burst": [.8875, 0, 0, 0, .1125], "homogeneous": [.55, .45]}[name]
    # Deterministic base distributions give exactly the specified pair scores.
    service = [[0.] * ref + [1.] for ref in (2, 6, 1, 1, 1, 1)]
    return PreparedData(["10001", "10002"], [(0,), (1,)], [1, 1], feasibility,
                        scores, feasibility / 2, np.ones((168, 2)), arr, service, {})


def save_csv(path: Path, rows: list[dict]) -> None:
    # Persist records with consistent column names. A list of rows from a single table shares
    # the first record’s column order.
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def paired_performance_summary(rows: list[dict], output: Path) -> None:
    # Print the traditional six-KPI DynaPlex table with all six policies. Use the same episode
    # rows for the CSVs, including auxiliary KPIs that do not fit in the compact terminal table.
    summary, wide = [], []
    original_format_rows = {}
    for policy in PAIRED_POLICIES:
        original_format_rows[policy] = [
            dict(average_cycle_time_hours=r["cycle_time_h"],
                 average_observed_time_in_system_hours=r["observed_time_h"],
                 scheduled_resource_utilization=r["utilization_pct"] / 100.0,
                 throughput_cases_per_day=r["throughput_per_day"],
                 completed_cases=r["completed"], unfinished_cases=r["unfinished"],
                 arrived_cases=r["admitted"], max_waiting_cases=r["max_waiting"],
                 cumulative_holding_cost=r["holding_steps"])
            for r in rows if r["policy"] == policy
        ]
    print_policy_summary_table(
        "MAIN OPERATIONAL POLICY COMPARISON (mean ± standard deviation)",
        original_format_rows,
    )
    print("Historical Weighted is included as a calibration comparator.")
    for metric, label in PAIRED_METRICS.items():
        cells = []
        for policy in PAIRED_POLICIES:
            x = np.asarray([row[metric] for row in rows if row["policy"] == policy])
            x = x[np.isfinite(x)]
            mean = float(x.mean()) if len(x) else math.nan
            sd = float(x.std(ddof=1)) if len(x) > 1 else math.nan
            cells.append(f"{mean:.3f} ± {sd:.3f}" if len(x) > 1 else
                         (f"{mean:.3f} (n=1)" if len(x) else "NA"))
            summary.append(dict(metric=metric, policy=policy, n=len(x), mean=mean, sd=sd))
        wide.append({"metric": metric, "label": label, **dict(zip(PAIRED_POLICIES, cells))})
    save_csv(output / "performance_summary.csv", summary)
    save_csv(output / "performance_summary_wide.csv", wide)
    print("Observed time uses accrued holding time of admitted cases (including unfinished).")
    print("Cycle time uses only completed cases. Task wait uses only started tasks.")
    if any(row["rejected"] for row in rows):
        warnings.warn("Some cases were capacity-rejected: policies may admit different "
                      "cohorts. Compare rejection and completion alongside time outcomes.")


# === STATISTICAL SIGNIFICANCE & LMM ANALYSIS ===
#
# The unit of analysis is a replication, NOT a case or a task. Build one row
# per shared seed with a column for each policy. An incomplete row is omitted
# as a whole; this keeps the design balanced and preserves pairing.
#
# Model: outcome = fixed policy mean + shared replication effect + residual.
# The shared effect is a random intercept (one variance across replications).
# Each policy gets its own residual variance. This is like Welch in allowing
# unequal variances, but keeps the pairing instead of assuming independence.
#
# For this balanced design, the random intercept can be integrated out exactly.
# The resulting covariance for one row is tau² * ones + diag(policy variances).
# The restricted likelihood (REML) is the likelihood of the n-1 independent
# centered contrasts of the full rows. Thus minimizing log(det(V)) + tr(V^-1 S)
# fits the model, with S the sample covariance across paired replications.
# The fixed-effect means are the policy column averages, with covariance V/n.
# This is a genuine heteroscedastic LMM fit via SciPy, not a homoscedastic
# MixedLM with a post-hoc adjustment.
#
# Contrast each pair on the same scale: policy A minus policy B. Use approximate
# normal/Wald inference with the fitted covariance. Holm adjusts all 15 p-values
# together. The 95% CIs are pointwise, NOT simultaneously corrected. We also
# export paired t-test sensitivity results, based directly on within-row
# differences; these do not assume the random-intercept covariance is correct.


def fit_heteroscedastic_lmm(y: np.ndarray) -> dict:
    # Estimate a random-intercept LMM by REML. Input rows are independent matched scenarios,
    # columns are policies; shared scenario variance and separate residual variances describe
    # the policy outcomes.
    from scipy.optimize import minimize

    if y.ndim != 2 or len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("REML requires at least three finite complete blocks.")
    n, k = y.shape
    # Rows are scenarios, not individual cases. Estimate covariance across
    # scenarios; scale it to improve numerical conditioning for optimization.
    sample_cov = np.cov(y, rowvar=False, ddof=1)
    scale = float(np.max(np.diag(sample_cov)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("All policy outcomes are constant across replications.")
    s = sample_cov / scale
    floor = 1e-8  # scaled variance, safeguards numerically degenerate outcomes

    def objective(p):
        # Evaluate the scaled REML objective and its analytic gradient. The first parameter is
        # the common variance; the remaining parameters are log residual variances, keeping the
        # residual variances positive.
        d = np.exp(p[1:])
        v = p[0] + np.diag(d)  # broadcasting adds tau² to every cell
        iv = np.linalg.solve(v, np.eye(k))
        f = np.linalg.slogdet(v)[1] + np.sum(iv * s)
        gmat = iv - iv @ s @ iv
        return float(f), np.r_[gmat.sum(), np.diag(gmat) * d]

    # Allow zero shared variance, but keep the residual covariance invertible.
    # Try multiple starting values and keep the best converged solution.
    bounds = [(0., 10.)] + [(np.log(floor), np.log(10.))] * k
    offdiag = s[np.triu_indices(k, 1)]
    starts = [0., max(0., float(offdiag.mean())), .25]
    fits = []
    for tau in starts:
        start = np.r_[tau, np.log(np.maximum(np.diag(s) - tau, 1e-3))]
        fit = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("Heteroscedastic REML did not converge; inspect raw KPI rows.")
    best = min(fits, key=lambda fit: fit.fun)
    tau2 = float(best.x[0] * scale)
    resid = np.exp(best.x[1:]) * scale
    cov = tau2 + np.diag(resid)
    boundary = bool(best.x[0] < 1e-7 or np.min(resid) <= 1.01 * floor * scale)
    return dict(means=y.mean(axis=0), cov_means=cov / n, tau2=tau2, residual=resid,
                sample_cov=sample_cov, fitted_cov=cov, boundary=boundary)


def holm(p: list[float]) -> np.ndarray:
    # Apply Holm’s step-down adjustment to one family of p-values. Sort by p-value, enforce
    # monotonic adjusted values, then restore the original pair order.
    values = np.asarray(p, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        (len(p) - np.arange(len(p))) * values[order]))
    return adjusted


def paired_matrix(rows: list[dict], metric: str):
    # Check that each seed has exactly one row per policy and a common scenario. Drop the whole
    # seed for this outcome if any policy lacks a finite value, so the analysis stays balanced.
    by_seed = {}
    for row in rows:
        block = by_seed.setdefault(row["replication_id"], {})
        if row["policy"] in block:
            raise ValueError("Duplicate policy within a replication.")
        block[row["policy"]] = row
    used, dropped, y = [], [], []
    # Pair by ID and verify the actual input tape fingerprint. Matching seed
    # numbers by themselves would not establish common exogenous inputs.
    for seed, block in sorted(by_seed.items()):
        if set(block) != set(PAIRED_POLICIES):
            raise ValueError(f"Replication {seed} does not have all {len(PAIRED_POLICIES)} policies.")
        for key in ("calendar_id", "scenario_sha256", "offered", "horizon_steps"):
            if len({r[key] for r in block.values()}) != 1:
                raise ValueError(f"Replication {seed} is not paired on {key}.")
        values = [block[p][metric] for p in PAIRED_POLICIES]
        # For instance, mean completed-case cycle time is undefined when a
        # policy completes no cases. Exclude the whole block for this metric.
        if np.isfinite(values).all():
            y.append(values)
            used.append(seed)
        else:
            dropped.append(seed)
    return np.asarray(y, dtype=float).reshape(-1, len(PAIRED_POLICIES)), used, dropped


def comparison_plot(y, metric, output):
    # Plot the same data used by the tests. Thin lines connect matched outcomes; boxes show the
    # distribution and points with bars show each policy mean and its pointwise t interval.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t

    n = len(y)
    x = np.arange(1, len(PAIRED_POLICIES) + 1)
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    ax.plot(x, y.T, color="#526779", lw=.65, alpha=.19, zorder=1)
    ax.boxplot(y, positions=x, widths=.32, showfliers=False,
               boxprops=dict(color="#087E80", lw=1.4),
               medianprops=dict(color="#087E80", lw=1.8))
    margin = (t.ppf(.975, n - 1) * y.std(axis=0, ddof=1) / np.sqrt(n)
              if n > 1 else None)
    ax.errorbar(x + .22, y.mean(axis=0), yerr=margin, fmt="o", capsize=4,
                color="#9B4A13", label="Mean and pointwise 95% t interval" if n > 1 else "Mean",
                zorder=4)
    ax.set_xticks(x, PAIRED_POLICIES)
    ax.set_ylabel(PAIRED_METRICS[metric])
    ax.set_title(f"Policy comparison across {n} matched replications", loc="left")
    ax.set_xlabel("Each thin line connects the six outcomes from one shared scenario")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="best")
    fig.savefig(output / "policy_comparison.png", dpi=300, facecolor="white")
    plt.close(fig)


def statistical_analysis(rows, metric, output):
    # Analyze one selected outcome from the existing episode rows; do not run the simulator
    # again. Report LMM contrasts and paired t-tests separately, and save both tables and the
    # plot.
    from scipy.stats import norm, t

    y, used, dropped = paired_matrix(rows, metric)
    n = len(y)
    print(f"\n=== STATISTICAL SIGNIFICANCE & LMM ANALYSIS ===\n"
          f"Outcome: {PAIRED_METRICS[metric]}; complete matched replications: {n}/{n+len(dropped)}")
    if dropped:
        warnings.warn(f"Excluded entire blocks with undefined outcomes: {dropped}")
    if n:
        comparison_plot(y, metric, output)
    metadata = dict(metric=metric, policies=list(PAIRED_POLICIES),
                    used_replication_ids=used, dropped_replication_ids=dropped,
                    model="REML: fixed policy means, replication random intercept, policy-specific residual variances",
                    contrast_intervals="pointwise approximate 95% Wald",
                    correction=f"Holm across {PAIRED_CONTRAST_COUNT} contrasts per method")
    fit = None
    try:
        fit = fit_heteroscedastic_lmm(y)
    except (ValueError, RuntimeError) as err:
        print(f"No LMM inference: {err}", file=sys.stderr)
        metadata["lmm_unavailable_reason"] = str(err)
    if fit is not None:
        metadata.update({k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in fit.items()})
        print(f"Random intercept variance: {fit['tau2']:.6g}")
        for p, var in zip(PAIRED_POLICIES, fit["residual"]):
            print(f"  {p:<22s} residual variance: {var:.6g}")
        if fit["boundary"]:
            warnings.warn("At least one variance is on/near its boundary (zero intercept "
                          "or residual floor). Treat Wald inference cautiously.")
    (output / "lmm_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    contrasts, sensitivity = [], []
    for i, j in itertools.combinations(range(len(PAIRED_POLICIES)), 2):
        names = dict(policy_a=PAIRED_POLICIES[i], policy_b=PAIRED_POLICIES[j], n=n)
        # The paired t-test operates on within-seed differences, not on
        # the two separate policy standard deviations printed in the KPI table.
        d = y[:, i] - y[:, j]
        if fit is not None:
            c = np.eye(len(PAIRED_POLICIES))[i] - np.eye(len(PAIRED_POLICIES))[j]
            estimate = float(c @ fit["means"])
            se = math.sqrt(float(c @ fit["cov_means"] @ c))
            margin = norm.ppf(.975) * se
            contrasts.append(dict(**names, mean_difference=estimate, se=se,
                                  ci95_low=estimate-margin, ci95_high=estimate+margin,
                                  p_raw=float(2 * norm.sf(abs(estimate / se)))))
        # Paired t-tests are available independently of LMM convergence.
        # Constant differences have no estimable sampling variance in this
        # test; keep the pair in the table and explicitly mark inference NA.
        estimate = float(d.mean()) if n else None
        dse = float(d.std(ddof=1) / math.sqrt(n)) if n >= 2 else None
        if n >= 2 and np.all(d == d[0]):
            dse = 0.0
        ok = dse is not None and dse > 0
        dm = float(t.ppf(.975, n-1) * dse) if ok else None
        sensitivity.append(dict(**names, mean_difference=estimate, se=dse,
                                ci95_low=estimate-dm if ok else None,
                                ci95_high=estimate+dm if ok else None,
                                p_raw=float(2*t.sf(abs(estimate/dse), n-1)) if ok else None))
    for label, records, filename in (
        ("LMM contrasts", contrasts, "lmm_pairwise_holm.csv"),
        ("Paired t-tests (sensitivity analysis)", sensitivity, "paired_t_sensitivity.csv"),
    ):
        if not records:
            continue
        # Count undefined tests in the prespecified 15-test family as p=1
        # for adjustment only, while preserving their undefined status in CSV.
        adjusted = holm([r["p_raw"] if r["p_raw"] is not None else 1. for r in records])
        for r, p_adj in zip(records, adjusted):
            r["p_holm"] = float(p_adj) if r["p_raw"] is not None else None
        print_paired_contrasts(label, records)
        save_csv(output / filename, records)


def print_paired_contrasts(label: str, records: list[dict]) -> None:
    # Use the same terminal layout for both statistical methods. A negative A-minus-B value
    # means policy A had a lower average KPI, not necessarily a better result if higher is
    # preferred.
    print(f"\n{label} (A − B). Pointwise 95% CIs; "
          f"Holm correction across {PAIRED_CONTRAST_COUNT} pairs.")
    print(f"{'Policy A':22s} {'Policy B':22s} {'Difference':>11s} {'SE':>10s} "
          f"{'95% CI':>24s} {'Holm p':>11s}")
    for r in records:
        ci = ("NA" if r["ci95_low"] is None else
              f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]")
        est = "NA" if r["mean_difference"] is None else f"{r['mean_difference']:.4f}"
        se = "NA" if r["se"] is None else f"{r['se']:.4f}"
        p = "NA" if r["p_holm"] is None else f"{r['p_holm']:.4g}"
        print(f"{r['policy_a']:22s} {r['policy_b']:22s} {est:>11s} "
              f"{se:>10s} {ci:>24s} {p:>11s}")


def parse_cli(argv=None):
    # Read the PowerShell/terminal options and reject unsupported combinations before starting
    # an experiment. No mode flag selects the original DynaPlex workflow.
    # Example full study: --mode paired --csv financial_log.csv
    # A CLI --replications value applies only to this invocation.
    parser = argparse.ArgumentParser(
        description="BPIC'12 v16: original DynaPlex workflow and six-policy paired study.",
        epilog=("No arguments select the original DynaPlex workflow with BASELINE_SEEDS. "
                "use --mode paired --replications 3 to check runtime before the 100-seed run."))
    parser.add_argument("--mode", choices=("dynaplex", "paired", "both"),
                        help="workflow (default: dynaplex; --demo selects paired)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, help="BPIC'12 event CSV (default financial_log.csv)")
    source.add_argument("--demo", choices=("light", "steady", "burst", "homogeneous"),
                        help="run a labelled synthetic paired experiment without historical data")
    legacy = parser.add_argument_group("DynaPlex workflow options (dynaplex or both)")
    legacy.add_argument("--ppo", action="store_true", help="enable the original PPO training")
    legacy.add_argument("--skip-legacy-baselines", action="store_true",
                        help="skip v12 baseline table, retaining DynaPlex checks and optional PPO")
    legacy.add_argument("--legacy-replications", type=int,
                        help="number of legacy baseline seeds; defaults to BASELINE_SEEDS")
    study = parser.add_argument_group("Paired study options (paired or both)")
    study.add_argument("--replications", type=int, help=f"override the paired count from BASELINE_SEEDS (currently {len(BASELINE_SEEDS)})")
    study.add_argument("--first-seed", type=int, help=f"override the first paired seed (currently {BASELINE_SEEDS.start})")
    study.add_argument("--metric", choices=PAIRED_METRICS, action="append",
                       help="override default analysis outcomes (repeat for multiple); "
                            f"default: {', '.join(PAIRED_ANALYSIS_METRICS)}")
    study.add_argument("--output", type=Path, help="new directory for paired CSVs and plot")
    args = parser.parse_args(argv)
    args.mode = args.mode or ("paired" if args.demo else "dynaplex")
    if args.demo and args.mode != "paired":
        parser.error("--demo is available only in paired mode.")
    if args.mode == "dynaplex" and any(v is not None for v in
            (args.replications, args.first_seed, args.metric, args.output)):
        parser.error("Use --mode paired or --mode both for paired-study options. "
                     "For v12 baseline runs, use --legacy-replications instead.")
    if args.mode == "paired" and (args.ppo or args.skip_legacy_baselines or
                                  args.legacy_replications is not None):
        parser.error("DynaPlex options require --mode dynaplex or --mode both.")
    if any(v is not None and v < 1 for v in (args.replications, args.legacy_replications)):
        parser.error("Replication counts must be positive.")
    if args.first_seed is not None and args.first_seed < 0:
        parser.error("--first-seed must be nonnegative.")
    args.csv = args.csv or Path(CSV_FILE)
    if not args.demo and not args.csv.is_file():
        parser.error(f"Cannot find {args.csv}. Supply --csv PATH or use --demo steady.")
    return args


def paired_seed_range(first_seed: int | None = None,
                      replications: int | None = None) -> range:
    """Use BASELINE_SEEDS as written unless a CLI override is supplied."""
    # Keep the configured range exactly as written unless a run-specific flag
    # overrides the starting seed or count. The range stop is exclusive.
    if first_seed is None and replications is None:
        return BASELINE_SEEDS
    start = BASELINE_SEEDS.start if first_seed is None else first_seed
    count = len(BASELINE_SEEDS) if replications is None else replications
    step = BASELINE_SEEDS.step
    return range(start, start + count * step, step)


def run_paired_experiment(args, data: PreparedData | None = None) -> None:
    """Six policy rules in DynaPlex under fixed inputs, followed by SciPy inference."""
    # Fail before a long run if the statistical/plotting packages are missing.
    # Coordinate the paired study: build one tape per seed, compile DynaPlex once, run six fresh
    # episodes per tape, and only then pass the collected KPI rows to SciPy.
    try:
        import scipy.optimize
        import scipy.stats
        import matplotlib
    except ModuleNotFoundError as e:
        if e.name in {"scipy", "matplotlib"}:
            raise SystemExit("Install paired-study packages in this interpreter: "
                             "python -m pip install scipy matplotlib") from e
        raise
    metrics = list(dict.fromkeys(args.metric or PAIRED_ANALYSIS_METRICS))
    if not metrics or any(m not in PAIRED_METRICS for m in metrics):
        raise SystemExit("Set PAIRED_ANALYSIS_METRICS to valid paired metric names.")
    path = args.csv
    prefix = f"synthetic_{args.demo}" if args.demo else "bpic12_paired"
    output = args.output or Path(f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output}. Choose a new directory.")
    if data is None:
        data = (demo_data(args.demo) if args.demo else
                prepare_bpic12_data(str(path), audit_dir=output))
    # In 'both', v12 has already written its two cleaning audit CSVs.
    seeds = paired_seed_range(args.first_seed, args.replications)
    if not seeds or min(seeds) < 0:
        raise SystemExit("Set BASELINE_SEEDS to a nonempty range of nonnegative seeds.")
    print(f"Paired DynaPlex seeds: {seeds[0]} through {seeds[-1]} "
          f"({len(seeds)} matched replications).", flush=True)
    tape_factory = PairedModel(data)
    # Generate inputs before dispatch starts. No policy can advance or alter
    # the arrival, route, calendar or task-service draw sequence for another policy.
    tapes = [tape_factory.tape(seed, MAX_EPISODE_STEPS) for seed in seeds]
    mdp_obj = BPIC12TaskAssignmentMDP(data, (tape_factory, tapes))
    # A missing engine or failed build is an error, not a standalone fallback.
    results = np.zeros(13, dtype=np.float64)
    print("Compiling the paired DynaPlex engine (all six policies)...", flush=True)
    bindings = {"MDP": BPIC12TaskAssignmentMDP, "Ctx": BPIC12Context,
                "State": State, "Stats": BPIC12Context.Stats}
    engine = dp.Engine(PairedDynaPlexRunner, mdp_obj, results,
                       type_bindings=bindings, checks=True)
    print("Compiled. Running matched episodes in DynaPlex.", flush=True)
    manifest = dict(mode=prefix, source_csv=str(path.resolve()) if not args.demo else None,
                    cleaning_summary=data.cleaning_summary, seeds=list(seeds), policies=list(PAIRED_POLICIES),
                    horizon_steps=MAX_EPISODE_STEPS, step_minutes=STEP_MINUTES,
                    case_capacity=MAX_CASES, resource_count=mdp_obj.num_resources, analysis_metrics=metrics,
                    multiple_testing="Holm across 15 pairs, separately per outcome and method",
                    workflow=args.mode,
                    engine="DynaPlex Engine", dynaplex_version=getattr(dp, "__version__", "unknown"),
                    matching_rule="original DynaPlex SPTPolicy (residual matching)",
                    numpy_version=np.__version__, python_version=sys.version.split()[0])
    (output / "run_config.json").write_text(json.dumps(manifest, indent=2, default=int), encoding="utf-8")
    print(f"{prefix}: {len(seeds)} matched replications; {mdp_obj.num_resources} resources; outputs: {output}", flush=True)
    rows = []
    # Write raw rows after each completed block, so a stopped run leaves a record.
    with (output / "replication_kpis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = None
        # One block = one scenario reused by all six policies. The outer loop
        # counts replications; the inner loop counts individual policy episodes.
        for i, seed in enumerate(seeds, 1):
            tape = tapes[i - 1]
            block = []
            for p, label in enumerate(PAIRED_POLICIES):
                print(f"  Block {i}/{len(seeds)} (seed {seed}): starting {label}", flush=True)
                start = perf_counter()
                if engine.call("run_episode", i - 1, seed, p) != tape.calendar_id:
                    raise RuntimeError(f"Native episode used a different calendar on seed {seed}.")
                row = native_paired_kpi_row(results, tape, p)
                row["runtime_s"] = round(perf_counter() - start, 3)
                block.append(row)
                print(f"    Finished {label} in {row['runtime_s']:.3f} s", flush=True)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(block[0]))
                writer.writeheader()
            writer.writerows(block)
            f.flush()
            rows.extend(block)
            if i == 1 or i % 5 == 0 or i == len(seeds):
                print(f"  Finished block {i}/{len(seeds)} (seed {seed})", flush=True)
    engine.close()
    paired_performance_summary(rows, output)
    print("\nRunning both statistical methods for: "
          + ", ".join(PAIRED_METRICS[m] for m in metrics), flush=True)
    # Analyze the same matched KPI rows for each outcome. Do not simulate again.
    for metric in metrics:
        result_dir = output / metric
        result_dir.mkdir()
        statistical_analysis(rows, metric, result_dir)
        print(f"Statistical tables and plot directory for {metric}: {result_dir}", flush=True)


# Resolve command-line help before importing DynaPlex.
if __name__ == "__main__":
    _run_args = parse_cli()


# =============================================================================
# ORIGINAL V12 DYNAPLEX WORKFLOW
# =============================================================================

try:
    import dynaplex as dp
except ModuleNotFoundError as e:
    if e.name == "dynaplex" and __name__ == "__main__":
        raise SystemExit("DynaPlex is not installed in this interpreter. "
                         "Use the same DynaPlex VS Code environment as the original workflow.") from e
    raise
from dynaplex.modelling import (
    AliasSampler,
    Array1D,
    gc as dp_gc,
    DiscreteDist,
    Featurizer,
    GlobalStateWriter,
    HorizonType,
    StateCategory,
    TrajectoryContext,
    Validity,
    assert_mdp,
    assert_policy_for_mdp,
    const_dataclass,
    featurizer,
    new_context,
)
from dynaplex.validation import mdp, policy

# Custom trajectory contexts let PolicyComparer return per-trajectory KPI arrays.
# DynaPlex versions expose this decorator from modelling (preferred) or top-level.
try:
    from dynaplex.modelling import trajectory_context
except ImportError:
    from dynaplex import trajectory_context


# =============================================================================
# DYNAPLEX STATE
# =============================================================================
#
# The State is the information needed to continue the simulation without looking
# back at the historical log. Historical data have already been converted into fixed
# MDP parameters before the episode starts.

@dataclass(slots=True)
class State:
    # Simulation clock in 15-minute steps.
    # The mutable snapshot of one simulated episode. Fixed-size case slots may be reused;
    # paired-mode offered-case IDs link each occupied slot back to its immutable scenario data.
    time_step: int

    # Scenario index sampled once at the beginning of the trajectory.
    calendar_scenario: int

    # Case arrays.
    # status:
    #   0 = unused slot or finished case
    #   1 = case is waiting for its current activity to be assigned
    #   2 = current activity is being processed
    case_status: NDArray[np.int64]
    case_trace: NDArray[np.int64]
    case_trace_pos: NDArray[np.int64]
    case_arrival_step: NDArray[np.int64]
    case_waiting_since: NDArray[np.int64]

    # Resource arrays.
    # resource_case = -1 means idle.
    resource_case: NDArray[np.int64]
    resource_activity: NDArray[np.int64]

    # remaining processing time:
    #   -1 = assignment was just made; random service duration is sampled in the
    #        next EVENT transition (randomness must stay out of ACTION transitions)
    #    0 = idle
    #   >0 = number of 15-minute steps still needed
    resource_remaining: NDArray[np.int64]
    resource_available: NDArray[np.int64]

    # Assignment-count bookkeeping retained for diagnostics / possible future extensions.
    assignment_counts: NDArray[np.int64]

    # Episode-level KPIs stored directly in the state.
    arrived_cases: int
    completed_cases: int
    rejected_arrivals_capacity: int
    sum_cycle_steps: int
    busy_resource_steps: int
    scheduled_resource_steps: int
    max_waiting_cases: int

    # Slot numbers can be recycled; offered case IDs are fixed by the tape.
    offered_case_ids: NDArray[np.int64]
    paired_scenario_index: int = -1
    category: StateCategory = StateCategory.AWAIT_EVENT


# =============================================================================
# CUSTOM TRAJECTORY CONTEXT FOR KPI COLLECTION
# =============================================================================

@trajectory_context
@dataclass(init=False)
class BPIC12Context(TrajectoryContext):
    """
    Per-trajectory statistics collected by DynaPlex PolicyComparer.

    Why this exists:
    - hand-written policies can be simulated manually with episode_kpis();
    - PPO returns an NNAgent, which does not expose get_action();
    - PolicyComparer can evaluate both heuristic policies and NNAgent policies;
    - custom context fields are returned in assessment.stats for every trajectory.

    The fields below mirror the final KPI counters already stored in State.
    """

    arrived_cases: int
    completed_cases: int
    unfinished_cases: int
    rejected_arrivals_capacity: int
    sum_cycle_steps: int
    busy_resource_steps: int
    scheduled_resource_steps: int
    max_waiting_cases: int

    def __init__(self, mdp: BPIC12TaskAssignmentMDP):
        # TrajectoryContext(mdp) initializes event RNG, policy RNG,
        # cumulative_cost, time_elapsed and action-validity bookkeeping.
        # Initialize DynaPlex trajectory bookkeeping, independent random streams and zeroed KPI
        # counters. The model updates these counters as the episode progresses.
        TrajectoryContext.__init__(self, mdp)

        # Custom statistics start at zero for every trajectory.
        self.arrived_cases = 0
        self.completed_cases = 0
        self.unfinished_cases = 0
        self.rejected_arrivals_capacity = 0
        self.sum_cycle_steps = 0
        self.busy_resource_steps = 0
        self.scheduled_resource_steps = 0
        self.max_waiting_cases = 0


# =============================================================================
# DYNAPLEX MDP
# =============================================================================

@mdp
@const_dataclass(init=False, slots=True)
class BPIC12TaskAssignmentMDP:
    """
    DynaPlex MDP for dynamic task assignment.

    Action encoding
    ---------------
    action 0 = PASS / advance time

    action 1 + activity * num_resources + resource
        = assign that resource to the oldest waiting case requiring that activity.

    Why activity-resource instead of case-resource?
    ------------------------------------------------
    A direct case-resource action space could be thousands of actions because many
    cases may be active at once. Using (activity, resource) keeps the action space at:

        1 + 6 * number_of_resources

    With 55 resources this is only 331 actions.

    The environment then selects the oldest waiting case requiring that activity.
    This keeps the MDP trainable while preserving the key decision:
        WHICH activity should WHICH resource work on?
    """

    num_resources: int
    num_actions: int
    max_cases: int
    arrival_horizon_steps: int
    max_episode_steps: int
    horizon_type: HorizonType

    # Historical parameters stored as fixed arrays.
    feasible: NDArray[np.int64]
    expected_service_steps: NDArray[np.int64]
    historical_resource_shares: NDArray[np.float64]
    trace_matrix: NDArray[np.int64]
    trace_lengths: NDArray[np.int64]
    calendar_scenarios: NDArray[np.int64]

    # Read-only scenario bank for the DynaPlex paired engine. Offsets and
    # case IDs are global across the bank, independent of policy admissions.
    paired_calendar_ids: NDArray[np.int64]
    paired_arrival_offsets: NDArray[np.int64]
    paired_trace_ids: NDArray[np.int64]
    paired_base_service: NDArray[np.int64]
    paired_trace_width: int
    paired_scaled_service: NDArray[np.int64]
    paired_service_stride: int

    # Discrete event samplers.
    arrival_dist: DiscreteDist
    arrival_sampler: AliasSampler
    trace_dist: DiscreteDist
    trace_sampler: AliasSampler
    calendar_dist: DiscreteDist
    calendar_sampler: AliasSampler

    # One empirical processing-time sampler per activity.
    service_dist_0: DiscreteDist
    service_dist_1: DiscreteDist
    service_dist_2: DiscreteDist
    service_dist_3: DiscreteDist
    service_dist_4: DiscreteDist
    service_dist_5: DiscreteDist
    service_sampler_0: AliasSampler
    service_sampler_1: AliasSampler
    service_sampler_2: AliasSampler
    service_sampler_3: AliasSampler
    service_sampler_4: AliasSampler
    service_sampler_5: AliasSampler

    # Historical resource samplers used only by HISTORICAL_WEIGHTED.
    hist_resource_dist_0: DiscreteDist
    hist_resource_dist_1: DiscreteDist
    hist_resource_dist_2: DiscreteDist
    hist_resource_dist_3: DiscreteDist
    hist_resource_dist_4: DiscreteDist
    hist_resource_dist_5: DiscreteDist
    hist_resource_sampler_0: AliasSampler
    hist_resource_sampler_1: AliasSampler
    hist_resource_sampler_2: AliasSampler
    hist_resource_sampler_3: AliasSampler
    hist_resource_sampler_4: AliasSampler
    hist_resource_sampler_5: AliasSampler

    def __init__(self, data: PreparedData, paired_inputs=None):
        # Store reusable calibrated inputs, historical samplers and optional paired replay
        # arrays. This constructs the model, not an individual episode.
        R = len(data.resources)
        assert R > 0, "At least one assignable resource is required"
        assert len(data.traces) > 0, "At least one cleaned historical trace is required"

        self.num_resources = R
        self.num_actions = 1 + N_ACTIVITIES * R
        self.max_cases = MAX_CASES
        self.arrival_horizon_steps = ARRIVAL_HORIZON_STEPS
        self.max_episode_steps = MAX_EPISODE_STEPS
        self.horizon_type = HorizonType.FINITE

        # DynaML treats plain NDArray annotations as rank-1.  Therefore the
        # multi-dimensional lookup tables are flattened before being stored in
        # the MDP.  Helper functions below convert (activity, resource), trace
        # positions and calendar coordinates back into one-dimensional indices.
        self.feasible = np.array(
            data.feasible, dtype=np.int64
        ).reshape(-1)
        self.expected_service_steps = np.array(
            data.expected_service_steps, dtype=np.int64
        ).reshape(-1)
        self.historical_resource_shares = np.array(
            data.historical_resource_shares, dtype=np.float64
        ).reshape(-1)

        # Pad historical traces to one fixed matrix for compiled indexing.
        n_traces = len(data.traces)
        # Build these tables in normal Python first, then flatten them before
        # DynaML compilation.
        trace_matrix_2d = np.full(
            (n_traces, MAX_TRACE_LENGTH), -1, dtype=np.int64
        )
        self.trace_lengths = np.zeros(n_traces, dtype=np.int64)

        for i, trace in enumerate(data.traces):
            L = min(len(trace), MAX_TRACE_LENGTH)
            self.trace_lengths[i] = L
            for j in range(L):
                trace_matrix_2d[i, j] = trace[j]

        self.trace_matrix = trace_matrix_2d.reshape(-1)

        # Original Python shape:
        #   [calendar_scenario, hour_of_week, resource]
        # Stored inside DynaPlex as a flat vector for DynaML compatibility.
        self.calendar_scenarios = make_calendar_scenarios(
            data.resource_hour_probability
        ).reshape(-1)

        (self.paired_calendar_ids, self.paired_arrival_offsets, self.paired_trace_ids,
         self.paired_base_service, self.paired_trace_width,
         self.paired_scaled_service, self.paired_service_stride) = build_native_scenario_bank(
            self.trace_matrix, self.max_episode_steps, self.num_resources, paired_inputs
        )

        # Precomputed alias samplers for fixed discrete distributions.
        #
        # They are constructed once here and reused in AWAIT_EVENT. This is the same
        # pattern as the DynaPlex airplane tutorial and is efficient for repeated
        # sampling from arrival, trace and service-time distributions.
        self.arrival_dist = DiscreteDist.custom(data.arrival_count_probs)
        self.arrival_sampler = self.arrival_dist.alias_sampler()

        trace_probs = normalize_probabilities([float(x) for x in data.trace_counts])
        self.trace_dist = DiscreteDist.custom(trace_probs)
        self.trace_sampler = self.trace_dist.alias_sampler()

        calendar_probs = [1.0 / N_CALENDAR_SCENARIOS] * N_CALENDAR_SCENARIOS
        self.calendar_dist = DiscreteDist.custom(calendar_probs)
        self.calendar_sampler = self.calendar_dist.alias_sampler()

        # Service samplers.
        self.service_dist_0 = DiscreteDist.custom(data.service_step_probs[0])
        self.service_dist_1 = DiscreteDist.custom(data.service_step_probs[1])
        self.service_dist_2 = DiscreteDist.custom(data.service_step_probs[2])
        self.service_dist_3 = DiscreteDist.custom(data.service_step_probs[3])
        self.service_dist_4 = DiscreteDist.custom(data.service_step_probs[4])
        self.service_dist_5 = DiscreteDist.custom(data.service_step_probs[5])

        self.service_sampler_0 = self.service_dist_0.alias_sampler()
        self.service_sampler_1 = self.service_dist_1.alias_sampler()
        self.service_sampler_2 = self.service_dist_2.alias_sampler()
        self.service_sampler_3 = self.service_dist_3.alias_sampler()
        self.service_sampler_4 = self.service_dist_4.alias_sampler()
        self.service_sampler_5 = self.service_dist_5.alias_sampler()

        # Historical resource-share samplers. Zero-probability infeasible resources
        # remain in the vector but are never selected by the distribution.
        resource_probs = []
        for a in range(N_ACTIVITIES):
            row = [float(data.historical_resource_shares[a, r]) for r in range(R)]
            if sum(row) <= 0:
                row = [float(data.feasible[a, r]) for r in range(R)]
            resource_probs.append(normalize_probabilities(row))

        self.hist_resource_dist_0 = DiscreteDist.custom(resource_probs[0])
        self.hist_resource_dist_1 = DiscreteDist.custom(resource_probs[1])
        self.hist_resource_dist_2 = DiscreteDist.custom(resource_probs[2])
        self.hist_resource_dist_3 = DiscreteDist.custom(resource_probs[3])
        self.hist_resource_dist_4 = DiscreteDist.custom(resource_probs[4])
        self.hist_resource_dist_5 = DiscreteDist.custom(resource_probs[5])

        self.hist_resource_sampler_0 = self.hist_resource_dist_0.alias_sampler()
        self.hist_resource_sampler_1 = self.hist_resource_dist_1.alias_sampler()
        self.hist_resource_sampler_2 = self.hist_resource_dist_2.alias_sampler()
        self.hist_resource_sampler_3 = self.hist_resource_dist_3.alias_sampler()
        self.hist_resource_sampler_4 = self.hist_resource_dist_4.alias_sampler()
        self.hist_resource_sampler_5 = self.hist_resource_dist_5.alias_sampler()

    # -------------------------------------------------------------------------
    # Small helpers used by MDP and policies
    # -------------------------------------------------------------------------

    def pair_index(self, activity: int, resource: int) -> int:
        # Flatten [activity, resource].
        # Example with 55 resources: activity 2, resource 7 -> 2*55+7 = 117.
        # Flatten a zero-based activity/resource pair into a lookup index. Unlike an action ID,
        # this index does not reserve space for PASS.
        return activity * self.num_resources + resource

    def trace_index(self, trace_id: int, position: int) -> int:
        # Flatten [trace_id, position].
        # Find one activity position in the flattened padded route table; each route has
        # MAX_TRACE_LENGTH reserved slots.
        return trace_id * MAX_TRACE_LENGTH + position

    def calendar_index(
        self,
        scenario: int,
        hour_of_week: int,
        resource: int,
    ) -> int:
        # Flatten [scenario, hour_of_week, resource].
        # Find one worker’s availability bit for an hour in a selected weekly calendar scenario.
        return (
            (scenario * 168 + hour_of_week) * self.num_resources
            + resource
        )

    def decode_activity(self, action: int) -> int:
        # Decode the activity from a positive assignment action. Subtract one first because
        # action 0 means PASS.
        return (action - 1) // self.num_resources

    def decode_resource(self, action: int) -> int:
        # Decode the worker from a positive assignment action. The remainder identifies its
        # position within the activity block.
        return (action - 1) % self.num_resources

    def encode_action(self, activity: int, resource: int) -> int:
        # Build the action ID for a worker and an activity. The transition will choose the
        # oldest case waiting for that activity.
        return 1 + activity * self.num_resources + resource

    def current_activity_of_case(self, state: State, case_idx: int) -> int:
        # Resolve a case slot’s current route activity using its fixed trace ID and its evolving
        # position in that trace.
        trace_id = int(state.case_trace[case_idx])
        pos = int(state.case_trace_pos[case_idx])
        return int(self.trace_matrix[self.trace_index(trace_id, pos)])

    def waiting_count(self, state: State) -> int:
        # Count ready but unassigned cases. Exclude cases currently in service and unused or
        # completed slots.
        count = 0
        for c in range(self.max_cases):
            if state.case_status[c] == 1:
                count += 1
        return count

    def active_count(self, state: State) -> int:
        # Count cases still in the system, both waiting and in service. This count contributes
        # to holding cost at each event tick.
        count = 0
        for c in range(self.max_cases):
            if state.case_status[c] != 0:
                count += 1
        return count

    def waiting_count_for_activity(self, state: State, activity: int) -> int:
        # Count waiting demand for one activity. This tells the validity check whether a worker
        # can be assigned to any case of that type.
        count = 0
        for c in range(self.max_cases):
            if state.case_status[c] == 1:
                if self.current_activity_of_case(state, c) == activity:
                    count += 1
        return count

    def oldest_waiting_case(self, state: State, activity: int) -> int:
        # Find the slot whose current activity has waited the longest. An exact tie keeps the
        # first slot encountered.
        chosen = -1
        oldest_step = state.time_step + 1
        for c in range(self.max_cases):
            if state.case_status[c] == 1:
                if self.current_activity_of_case(state, c) == activity:
                    t = int(state.case_waiting_since[c])
                    if t < oldest_step:
                        oldest_step = t
                        chosen = c
        return chosen

    def oldest_waiting_age(self, state: State, activity: int) -> int:
        # Measure waiting age in simulation steps, since that activity became ready. Return zero
        # if no case is waiting for it.
        c = self.oldest_waiting_case(state, activity)
        if c < 0:
            return 0
        return state.time_step - int(state.case_waiting_since[c])

    def assignment_is_valid(self, state: State, action: int) -> bool:
        # Check demand, idle status, calendar availability and worker eligibility before
        # applying an assignment. The reserved PASS action is always legal.
        if action <= 0:
            return True

        activity = self.decode_activity(action)
        resource = self.decode_resource(action)

        # A busy worker cannot receive another task.
        if state.resource_case[resource] >= 0:
            return False
        # The worker must be available in the sampled weekly calendar.
        if state.resource_available[resource] == 0:
            return False
        # Historical evidence must support this activity-resource combination.
        # This is the common feasibility restriction used by Random/FIFO/SPT/PPO.
        if self.feasible[self.pair_index(activity, resource)] == 0:
            return False
        return self.waiting_count_for_activity(state, activity) > 0

    def any_assignment_valid(self, state: State) -> bool:
        # Decide whether another dispatch can happen at the current clock time. Test positive
        # actions only, because PASS does not assign work.
        for a in range(1, self.num_actions):
            if self.assignment_is_valid(state, a):
                return True
        return False

    def sample_service_steps(
        self,
        activity: int,
        resource: int,
        context: BPIC12Context,
    ) -> int:
        # DynaML has stricter block scoping than normal Python:
        # a variable first created inside an if/else/loop is not automatically
        # visible after that block. Therefore variables used later are declared
        # here in the outer function scope before any conditional logic.
        # Legacy event-mode draw: sample an activity-level service duration and scale it by
        # worker capability. Paired mode instead replays the baseline draw and uses precomputed
        # scaling.
        base = 1
        expected_pair = 1
        reference = 0
        n = 0
        scaled = 1

        # Draw an empirical activity-level duration in the EVENT transition.
        if activity == 0:
            base = self.service_sampler_0.sample(context.rng)
        elif activity == 1:
            base = self.service_sampler_1.sample(context.rng)
        elif activity == 2:
            base = self.service_sampler_2.sample(context.rng)
        elif activity == 3:
            base = self.service_sampler_3.sample(context.rng)
        elif activity == 4:
            base = self.service_sampler_4.sample(context.rng)
        else:
            base = self.service_sampler_5.sample(context.rng)

        # Resource capability enters through the pair-specific expected duration.
        # This keeps the empirical activity variation while allowing historically
        # faster/slower resources to affect the realized processing time.
        expected_pair = int(
            self.expected_service_steps[
                self.pair_index(activity, resource)
            ]
        )

        # Build one activity-level reference duration across feasible resources.
        # `reference` and `n` were declared above so DynaML can safely use them
        # after the loop and after the if/else below.
        for r in range(self.num_resources):
            if self.feasible[self.pair_index(activity, r)] == 1:
                reference += int(
                    self.expected_service_steps[
                        self.pair_index(activity, r)
                    ]
                )
                n += 1

        if n > 0:
            reference = max(1, reference // n)
        else:
            reference = 1

        # Scale the empirical activity draw by the resource's expected capability.
        scaled = max(
            1,
            int(round(base * expected_pair / reference)),
        )
        return min(MAX_SERVICE_STEPS, scaled)

    def sample_historical_resource(
        self,
        activity: int,
        context: BPIC12Context,
    ) -> int:
        # Used only by HISTORICAL_WEIGHTED policy.
        # Draw a candidate worker from the historical distribution for this activity. The policy
        # checks whether that worker is valid in the current state.
        if activity == 0:
            return self.hist_resource_sampler_0.sample(context.policy_rng)
        elif activity == 1:
            return self.hist_resource_sampler_1.sample(context.policy_rng)
        elif activity == 2:
            return self.hist_resource_sampler_2.sample(context.policy_rng)
        elif activity == 3:
            return self.hist_resource_sampler_3.sample(context.policy_rng)
        elif activity == 4:
            return self.hist_resource_sampler_4.sample(context.policy_rng)
        return self.hist_resource_sampler_5.sample(context.policy_rng)

    # -------------------------------------------------------------------------
    # Trajectory context and initial state
    # -------------------------------------------------------------------------

    def make_context(self) -> BPIC12Context:
        # DynaPlex uses this context for simulation and PolicyComparer statistics.
        # Give the DynaPlex engine a fresh context for one trajectory, including its RNGs and
        # counters.
        return BPIC12Context(self)

    def get_initial_state(self, context: BPIC12Context) -> State:
        # Start with an empty system and idle resources. The calendar is set by the first legacy
        # event, or injected by the paired runner before the first event.
        return State(
            time_step=0,
            calendar_scenario=-1,
            case_status=np.zeros(self.max_cases, dtype=np.int64),
            case_trace=np.full(self.max_cases, -1, dtype=np.int64),
            case_trace_pos=np.zeros(self.max_cases, dtype=np.int64),
            case_arrival_step=np.zeros(self.max_cases, dtype=np.int64),
            case_waiting_since=np.zeros(self.max_cases, dtype=np.int64),
            resource_case=np.full(self.num_resources, -1, dtype=np.int64),
            resource_activity=np.full(self.num_resources, -1, dtype=np.int64),
            resource_remaining=np.zeros(self.num_resources, dtype=np.int64),
            resource_available=np.zeros(self.num_resources, dtype=np.int64),
            assignment_counts=np.zeros(
                N_ACTIVITIES * self.num_resources, dtype=np.int64
            ),
            arrived_cases=0,
            completed_cases=0,
            rejected_arrivals_capacity=0,
            sum_cycle_steps=0,
            busy_resource_steps=0,
            scheduled_resource_steps=0,
            max_waiting_cases=0,
            offered_case_ids=np.full(self.max_cases, -1, dtype=np.int64),
            category=StateCategory.AWAIT_EVENT,
        )

    # -------------------------------------------------------------------------
    # EVENT transition: randomness and passage of time
    # -------------------------------------------------------------------------

    def modify_state_with_event(
        self,
        state: State,
        context: BPIC12Context,
    ) -> None:
        """
        Advance the system by one 15-minute step.

        Randomness belongs here:
        - sample the episode's calendar scenario;
        - sample service durations for newly assigned work;
        - sample the number of new cases;
        - sample a historical trace for every new case.

        The action transition never draws random numbers.
        """

        # Sample one resource-calendar scenario at the start of the episode.
        if state.calendar_scenario < 0:
            state.calendar_scenario = self.calendar_sampler.sample(context.rng)

        # Holding cost:
        # Add +1 for every unfinished case for every 15-minute time step.
        #
        # Example:
        #   100 active cases during this step -> cost += 100
        #
        # Summed over time, this is proportional to total case-time in the system.
        # Therefore a policy that completes cases sooner receives lower cumulative cost.
        active_before = self.active_count(state)
        context.cumulative_cost += float(active_before)

        # Update resource availability for this point in the repeating 168-hour week.
        hour_of_week = (state.time_step // STEPS_PER_HOUR) % 168
        for r in range(self.num_resources):
            state.resource_available[r] = int(
                self.calendar_scenarios[
                    self.calendar_index(
                        state.calendar_scenario,
                        hour_of_week,
                        r,
                    )
                ]
            )
            if state.resource_available[r] == 1:
                state.scheduled_resource_steps += 1

        # Newly assigned jobs have remaining=-1. Their random service duration is
        # generated here, then all busy work advances by one step.
        for r in range(self.num_resources):
            case_idx = int(state.resource_case[r])

            if case_idx >= 0:
                state.busy_resource_steps += 1

                if state.resource_remaining[r] < 0:
                    activity = int(state.resource_activity[r])
                    if state.paired_scenario_index >= 0:
                        # Use the scenario's stable offered-case ID plus the
                        # route position, not the current worker or case slot.
                        # The base draw is shared; worker scaling can differ.
                        offered = int(state.offered_case_ids[case_idx])
                        pos = int(state.case_trace_pos[case_idx])
                        assert offered >= 0, "Busy case has no offered-case identity"
                        base = int(self.paired_base_service[offered * self.paired_trace_width + pos])
                        idx = (activity * self.paired_service_stride + base) * self.num_resources + r
                        state.resource_remaining[r] = int(self.paired_scaled_service[idx])
                    else:
                        state.resource_remaining[r] = self.sample_service_steps(
                            activity, r, context
                        )

                state.resource_remaining[r] -= 1

                # Task completion.
                if state.resource_remaining[r] <= 0:
                    state.resource_remaining[r] = 0
                    state.resource_case[r] = -1
                    state.resource_activity[r] = -1

                    # Move the case to its next activity in the sampled trace.
                    next_pos = int(state.case_trace_pos[case_idx]) + 1
                    trace_id = int(state.case_trace[case_idx])

                    if next_pos >= int(self.trace_lengths[trace_id]):
                        # All required W activities are complete.
                        state.completed_cases += 1
                        state.sum_cycle_steps += (
                            state.time_step + 1
                            - int(state.case_arrival_step[case_idx])
                        )
                        state.case_status[case_idx] = 0
                        state.case_trace[case_idx] = -1
                        state.case_trace_pos[case_idx] = 0
                    else:
                        # The next activity is now waiting for assignment.
                        state.case_trace_pos[case_idx] = next_pos
                        state.case_status[case_idx] = 1
                        state.case_waiting_since[case_idx] = state.time_step + 1

        # New case arrivals are exogenous events: the policy cannot decide when a
        # customer/application enters the system.
        #
        # Therefore arrivals are sampled here in AWAIT_EVENT, not in AWAIT_ACTION.
        if state.time_step < self.arrival_horizon_steps:
            offered_begin = 0
            arrivals = 0
            if state.paired_scenario_index >= 0:
                offset = state.paired_scenario_index * (self.max_episode_steps + 1) + state.time_step
                # Adjacent cumulative offsets give the IDs of all cases
                # offered at this tick, before any admission decisions.
                offered_begin = int(self.paired_arrival_offsets[offset])
                arrivals = int(self.paired_arrival_offsets[offset + 1]) - offered_begin
            else:
                arrivals = self.arrival_sampler.sample(context.rng)

            for arrival_index in range(arrivals):
                free_slot = -1
                for c in range(self.max_cases):
                    if state.case_status[c] == 0:
                        free_slot = c
                        break

                if free_slot < 0:
                    state.rejected_arrivals_capacity += 1
                else:
                    trace_id = 0
                    if state.paired_scenario_index >= 0:
                        offered = offered_begin + arrival_index
                        trace_id = int(self.paired_trace_ids[offered])
                        # Record the stable ID now. Recycled case slots do
                        # not change the route or service draws of this case.
                        state.offered_case_ids[free_slot] = offered
                    else:
                        trace_id = self.trace_sampler.sample(context.rng)
                    state.case_status[free_slot] = 1
                    state.case_trace[free_slot] = trace_id
                    state.case_trace_pos[free_slot] = 0
                    state.case_arrival_step[free_slot] = state.time_step + 1
                    state.case_waiting_since[free_slot] = state.time_step + 1
                    state.arrived_cases += 1

        # One event transition equals one discrete time step.
        state.time_step += 1
        context.time_elapsed += 1

        waiting_now = self.waiting_count(state)
        if waiting_now > state.max_waiting_cases:
            state.max_waiting_cases = waiting_now

        # Mirror final/reporting counters into the trajectory context.
        # PolicyComparer collects these fields for every trajectory, including PPO.
        context.arrived_cases = state.arrived_cases
        context.completed_cases = state.completed_cases
        context.unfinished_cases = self.active_count(state)
        context.rejected_arrivals_capacity = state.rejected_arrivals_capacity
        context.sum_cycle_steps = state.sum_cycle_steps
        context.busy_resource_steps = state.busy_resource_steps
        context.scheduled_resource_steps = state.scheduled_resource_steps
        context.max_waiting_cases = state.max_waiting_cases

        # STRICT ONE-WEEK FINAL CONDITION.
        #
        # Once the simulation clock reaches 672 steps (= 7 days), stop the
        # episode immediately.  We do NOT continue processing remaining cases.
        #
        # Example:
        #   arrived_cases   = 1,900
        #   completed_cases = 1,650
        #   active cases    =   250
        #
        # The 250 active cases are reported as unfinished_cases at the one-week cutoff rather
        # than being allowed to drain after the experimental horizon.
        if state.time_step >= self.max_episode_steps:
            state.category = StateCategory.FINAL
        else:
            state.category = StateCategory.AWAIT_ACTION

    # -------------------------------------------------------------------------
    # ACTION transition: controllable assignment decisions
    # -------------------------------------------------------------------------

    def modify_state_with_action(
        self,
        state: State,
        context: BPIC12Context,
        action: int,
    ) -> None:
        """
        Apply one assignment decision.

        action 0 = PASS.
        PASS means: "stop assigning at the current simulated time and let the next
        external event/time step happen."
        assignment action = choose an activity-resource pair.

        The oldest waiting case requiring that activity is selected automatically.
        This keeps the PPO action space compact and makes FIFO easy to interpret.
        """
        # DynaML supports single comparisons but not Python chained comparisons
        # such as: 0 <= action < self.num_actions.
        assert action >= 0, "Action must be non-negative"
        assert action < self.num_actions, "Action must be smaller than num_actions"

        if action == 0:
            state.category = StateCategory.AWAIT_EVENT
            return

        assert self.assignment_is_valid(state, action), "Policy selected an invalid assignment action"

        activity = self.decode_activity(action)
        resource = self.decode_resource(action)
        case_idx = self.oldest_waiting_case(state, activity)
        assert case_idx >= 0, "A valid assignment must have a waiting case"

        # Mark task and resource as processing.
        state.case_status[case_idx] = 2
        state.resource_case[resource] = case_idx
        state.resource_activity[resource] = activity

        # -1 means "sample the actual empirical duration in the next EVENT".
        state.resource_remaining[resource] = -1

        idx = activity * self.num_resources + resource
        state.assignment_counts[idx] += 1

        # Several assignments can occur at the same simulated time.
        # Example: if three workers are idle and three compatible tasks are waiting,
        # the policy can make three consecutive assignment decisions before time moves.
        # Otherwise advance automatically to the next event/time step.
        if self.any_assignment_valid(state):
            state.category = StateCategory.AWAIT_ACTION
        else:
            state.category = StateCategory.AWAIT_EVENT

    def write_action_validity(self, state: State, valid: Validity) -> None:
        # PASS is always valid.
        # Publish the full action mask that DynaPlex and PPO use. Preserve the encoded order and
        # always enable PASS.
        valid.set(0, True)

        for action in range(1, self.num_actions):
            valid.set(action, self.assignment_is_valid(state, action))


# =============================================================================
# BASELINE / CALIBRATION POLICIES
# =============================================================================

@policy
@const_dataclass(slots=True)
class RandomPolicy:
    # Revised Random selects a feasible waiting activity uniformly, then selects one of its
    # valid workers uniformly.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """
        Random baseline over VALID assignments only.

        Random does not ignore feasibility: it still respects worker availability,
        busy status and the historical activity-resource feasibility matrix.

        The policy RNG is used here, not the event RNG. This keeps policy randomness
        separate from exogenous randomness such as arrivals and service durations.
        """

        # NEW FAIR-RANDOM SAMPLING:
        # The previous version sampled uniformly over valid (activity, resource) PAIRS.
        # This gives activities with many feasible/available workers more probability.
        #
        # Example:
        #   Task 1 has 10 valid workers, Task 2 has 2 valid workers.
        # Pair-uniform sampling makes Task 1 about five times more likely to be chosen.
        #
        # Here Random first chooses uniformly among waiting activities that currently
        # have at least one valid worker, then uniformly among valid workers for that
        # chosen activity. This keeps Random a neutral baseline rather than implicitly
        # favoring activities with a larger feasible-resource set.

        eligible_activity_count = 0

        for a in range(N_ACTIVITIES):
            has_valid_resource = False
            for r in range(self.mdp.num_resources):
                action = self.mdp.encode_action(a, r)
                if self.mdp.assignment_is_valid(state, action):
                    has_valid_resource = True

            if has_valid_resource:
                eligible_activity_count += 1

        if eligible_activity_count == 0:
            return 0

        chosen_activity_rank = context.policy_rng.choice(eligible_activity_count)
        chosen_activity = -1
        seen_activity = 0

        for a in range(N_ACTIVITIES):
            has_valid_resource = False
            for r in range(self.mdp.num_resources):
                action = self.mdp.encode_action(a, r)
                if self.mdp.assignment_is_valid(state, action):
                    has_valid_resource = True

            if has_valid_resource:
                if seen_activity == chosen_activity_rank:
                    chosen_activity = a
                seen_activity += 1

        if chosen_activity < 0:
            return 0

        valid_resource_count = 0

        for r in range(self.mdp.num_resources):
            action = self.mdp.encode_action(chosen_activity, r)
            if self.mdp.assignment_is_valid(state, action):
                valid_resource_count += 1

        if valid_resource_count == 0:
            return 0

        chosen_resource_rank = context.policy_rng.choice(valid_resource_count)
        seen_resource = 0

        for r in range(self.mdp.num_resources):
            action = self.mdp.encode_action(chosen_activity, r)
            if self.mdp.assignment_is_valid(state, action):
                if seen_resource == chosen_resource_rank:
                    return action
                seen_resource += 1

        return 0


@policy
@const_dataclass(slots=True)
class FIFOPolicy:
    # Select the activity with the longest current wait, then the first valid worker for it. If
    # that activity is blocked, the original rule can pass.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """
        FIFO / longest-waiting baseline.

        First find which activity has the oldest waiting case. Then assign the first
        available feasible worker to that activity.

        FIFO focuses on waiting age, not expected processing speed.
        """
        best_activity = -1
        best_age = -1

        for a in range(N_ACTIVITIES):
            age = self.mdp.oldest_waiting_age(state, a)
            if self.mdp.waiting_count_for_activity(state, a) > 0 and age > best_age:
                best_age = age
                best_activity = a

        if best_activity < 0:
            return 0

        for r in range(self.mdp.num_resources):
            action = self.mdp.encode_action(best_activity, r)
            if self.mdp.assignment_is_valid(state, action):
                return action

        return 0


@policy
@const_dataclass(slots=True)
class SPTPolicy:
    # Matching-based SPT maximizes simultaneous feasible assignments and then minimizes their
    # total estimated duration. It emits one action and replans the remaining batch.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """
        Shortest Processing Time (SPT).

        Among all valid activity-resource assignments, choose assignments using
        historically expected processing times.

        This implementation extends the single-pair SPT rule to a matching-based
        batch heuristic: all currently available resources and waiting activity
        instances are considered together before one assignment is returned.
        """

        # NEW MATCHING-BASED SPT
        # ----------------------
        # Standard greedy SPT selects only the single currently fastest pair.
        # That can waste a flexible/fast worker on an activity for which another
        # resource is nearly as good, while leaving a later activity with a very
        # poor resource.
        #
        # Example:
        #                 Task 1   Task 2
        #   Resource A      2        3
        #   Resource B      3       10
        #
        # Greedy SPT chooses A->Task1 = 2 first. If B then receives Task2 = 10,
        # the two simultaneous assignments have expected total processing time 12.
        #
        # A batch matching instead sees:
        #   B->Task1 = 3
        #   A->Task2 = 3
        # for expected total processing time 6.
        #
        # At every decision epoch we therefore solve the CURRENT bipartite
        # resource-allocation problem:
        #
        #   left side  = currently idle + available resources
        #   right side = currently waiting activity instances
        #   edge       = historically feasible resource-activity combination
        #   edge cost  = expected_service_steps[activity, resource]
        #
        # The matching has two priorities:
        #   1. assign as many currently possible tasks as possible;
        #   2. among maximum-cardinality matchings, minimize total expected
        #      processing time.
        #
        # Activity instances of the same activity are interchangeable in this MDP
        # because an (activity, resource) action automatically serves the OLDEST
        # waiting case requiring that activity. Therefore the matching can use an
        # activity capacity equal to its current waiting count instead of creating
        # thousands of separate case nodes.
        #
        # DynaPlex still requests ONE action at a time. We compute the full current
        # matching, return one pair from it, DynaPlex applies that assignment, and
        # get_action() is called again at the same simulated time if more assignments
        # remain possible. The matching is then recomputed for the reduced state.

        R = self.mdp.num_resources
        INF = 10**9

        # The real state does not change while this policy computes a matching.
        # Count waiting cases ONCE, instead of rescanning all MAX_CASES slots
        # once for each activity and again for every residual edge relaxation.
        demand = np.zeros(N_ACTIVITIES, dtype=np.int64)
        for c in range(self.mdp.max_cases):
            if state.case_status[c] == 1:
                a = self.mdp.current_activity_of_case(state, c)
                demand[a] += 1

        # Cache the real-state eligibility of each edge once per call.
        # This is exactly assignment_is_valid for positive actions, with the
        # already-computed waiting demand replacing its full case scan.
        # INF denotes a forbidden edge. Temporary matches are NOT real resource
        # assignments and must be allowed to move along reverse residual edges.
        edge_costs = np.full(N_ACTIVITIES * R, INF, dtype=np.int64)
        for r in range(R):
            if state.resource_case[r] < 0 and state.resource_available[r] == 1:
                for a in range(N_ACTIVITIES):
                    if demand[a] > 0:
                        idx = self.mdp.pair_index(a, r)
                        if self.mdp.feasible[idx] != 0:
                            edge_costs[idx] = self.mdp.expected_service_steps[idx]

        match_resource = np.full(R, -1, dtype=np.int64)
        assigned_count = np.zeros(N_ACTIVITIES, dtype=np.int64)

        # Same successive shortest augmenting path algorithm as before:
        # maximize cardinality, then minimize total historical duration score.
        for _augmentation in range(R):
            dist_resource = np.full(R, INF, dtype=np.int64)
            dist_activity = np.full(N_ACTIVITIES, INF, dtype=np.int64)
            prev_resource_for_activity = np.full(N_ACTIVITIES, -1, dtype=np.int64)

            for r in range(R):
                if match_resource[r] < 0:
                    if state.resource_case[r] < 0:
                        if state.resource_available[r] == 1:
                            dist_resource[r] = 0

            # Negative reverse costs require Bellman-Ford-style relaxation.
            # Stop when a complete forward/reverse pass makes no changes:
            # repeating identical passes cannot improve the shortest paths.
            for _relax in range(R + N_ACTIVITIES):
                changed = False
                for r in range(R):
                    if dist_resource[r] < INF:
                        for a in range(N_ACTIVITIES):
                            if match_resource[r] != a:
                                edge_cost = int(edge_costs[self.mdp.pair_index(a, r)])
                                if edge_cost < INF:
                                    candidate = dist_resource[r] + edge_cost
                                    if candidate < dist_activity[a]:
                                        dist_activity[a] = candidate
                                        prev_resource_for_activity[a] = r
                                        changed = True

                for r in range(R):
                    matched_activity = int(match_resource[r])
                    if matched_activity >= 0:
                        if dist_activity[matched_activity] < INF:
                            matched_cost = int(
                                edge_costs[self.mdp.pair_index(matched_activity, r)]
                            )
                            candidate = dist_activity[matched_activity] - matched_cost
                            if candidate < dist_resource[r]:
                                dist_resource[r] = candidate
                                changed = True

                if not changed:
                    break

            # Find the cheapest reachable activity with unused capacity.
            end_activity = -1
            end_distance = INF
            for a in range(N_ACTIVITIES):
                if assigned_count[a] < demand[a]:
                    if dist_activity[a] < end_distance:
                        end_distance = int(dist_activity[a])
                        end_activity = a

            # No augmenting path means the current matching has maximum
            # cardinality. Further attempts cannot change it.
            if end_activity < 0:
                break

            # Reroute temporary matches along the alternating path. Each
            # intermediate activity loses and gains one match; only the
            # terminal activity gains one unit of assigned capacity.
            current_activity = end_activity
            for _path_step in range(R):
                if current_activity < 0:
                    break
                r = int(prev_resource_for_activity[current_activity])
                assert r >= 0, "Missing predecessor in SPT augmenting path"
                old_activity = int(match_resource[r])
                match_resource[r] = current_activity
                current_activity = old_activity

            assert current_activity < 0, "SPT augmenting path did not reach a free resource"
            assigned_count[end_activity] += 1

        # DynaPlex requests one action, so return the cheapest matched pair.
        # Resource iteration and strict comparison preserve the original
        # deterministic tie-breaking rule. The next call recomputes all demand
        # and eligibility after the real state changes.
        best_action = 0
        best_time = INF
        for r in range(R):
            a = int(match_resource[r])
            if a >= 0:
                t = int(edge_costs[self.mdp.pair_index(a, r)])
                if t < best_time:
                    best_time = t
                    best_action = self.mdp.encode_action(a, r)

        return best_action


@policy
@const_dataclass(slots=True)
class HistoricalWeightedPolicy:
    # Calibration comparator that selects workers using historical assignment shares, subject to
    # current validity.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """
        Calibration diagnostic, NOT an optimized operational policy.

        First choose the oldest waiting activity. Then choose a worker using the
        historical assignment shares as probabilities.

        Example:
            historically for Validate:
                A = 50%, B = 30%, C = 20%
        then A is sampled more often, but B/C remain possible when valid.

        This answers:
            "Can the simulated resource structure reproduce the historical worker mix
             if resource choice is explicitly guided by history?"
        If the sampled worker is unavailable, retry and then fall back to any valid worker.
        """
        oldest_activity = -1
        oldest_age = -1

        for a in range(N_ACTIVITIES):
            if self.mdp.waiting_count_for_activity(state, a) > 0:
                age = self.mdp.oldest_waiting_age(state, a)
                if age > oldest_age:
                    oldest_age = age
                    oldest_activity = a

        if oldest_activity < 0:
            return 0

        for _ in range(self.mdp.num_resources * 2):
            r = self.mdp.sample_historical_resource(oldest_activity, context)
            action = self.mdp.encode_action(oldest_activity, r)
            if self.mdp.assignment_is_valid(state, action):
                return action

        for r in range(self.mdp.num_resources):
            action = self.mdp.encode_action(oldest_activity, r)
            if self.mdp.assignment_is_valid(state, action):
                return action

        return 0




# =============================================================================
# PPO FEATURIZER
# =============================================================================

@featurizer
@dataclass(slots=True)
class BPIC12Featurizer(Featurizer):
    """
    Compact state representation for PPO.

    The neural network does not need the raw event log. It receives a summary of the
    CURRENT decision state: workload, waiting ages, resource availability/busy status,
    and remaining processing time.

    Rather than exposing every case slot, PPO observes:
    - normalized time and system size,
    - waiting counts and oldest waits by activity,
    - availability/busy/remaining-time information per resource.
    """
    mdp: Final[BPIC12TaskAssignmentMDP]
    v: Final[GlobalStateWriter]

    def write_features(self, state: State) -> None:
        # Write PPO features in a fixed order: system totals, per-activity waiting information,
        # then worker status. Normalize counts and durations to model scales.
        self.v.append(state.time_step / self.mdp.max_episode_steps)
        self.v.append(self.mdp.active_count(state) / self.mdp.max_cases)
        self.v.append(self.mdp.waiting_count(state) / self.mdp.max_cases)

        for a in range(N_ACTIVITIES):
            self.v.append(
                self.mdp.waiting_count_for_activity(state, a) / self.mdp.max_cases
            )
            self.v.append(
                self.mdp.oldest_waiting_age(state, a) / self.mdp.max_episode_steps
            )

        for r in range(self.mdp.num_resources):
            busy = 1.0 if state.resource_case[r] >= 0 else 0.0
            self.v.append(float(state.resource_available[r]))
            self.v.append(busy)

            remaining = int(state.resource_remaining[r])
            if remaining < 0:
                remaining = 0
            self.v.append(remaining / MAX_SERVICE_STEPS)


# =============================================================================
# EVALUATION HELPERS
# =============================================================================

def episode_kpis(mdp_obj: BPIC12TaskAssignmentMDP, policy_obj, *, seed: int) -> dict:
    """
    Run one full trajectory and return BEP-friendly system-level KPIs.

    These metrics are for comparing POLICIES after the environment is constructed:
    - completed-case cycle time within the one-week horizon,
    - utilization over the one week,
    - throughput over the one week,
    - completed and unfinished cases at the one-week cutoff,
    - queue size,
    - holding cost.

    Important:
    Because the experiment stops after one simulated week, unfinished cases do not
    contribute a completed cycle time.  Therefore unfinished_cases is reported
    alongside average_cycle_time_hours.
    """
    context = new_context(mdp_obj, seed)
    state = mdp_obj.get_initial_state(context)

    decisions = 0

    while state.category != StateCategory.FINAL:
        if state.category == StateCategory.AWAIT_EVENT:
            mdp_obj.modify_state_with_event(state, context)

        elif state.category == StateCategory.AWAIT_ACTION:
            action = policy_obj.get_action(state, context)
            mdp_obj.modify_state_with_action(state, context, action)
            decisions += 1

        else:
            raise RuntimeError(f"Unexpected category: {state.category}")

    avg_cycle_hours = math.nan
    if state.completed_cases > 0:
        avg_cycle_hours = (
            state.sum_cycle_steps / state.completed_cases
            * STEP_MINUTES / 60.0
        )

    scheduled_utilization = math.nan
    if state.scheduled_resource_steps > 0:
        scheduled_utilization = (
            state.busy_resource_steps / state.scheduled_resource_steps
        )

    elapsed_hours = state.time_step * STEP_MINUTES / 60.0
    throughput_per_day = (
        state.completed_cases / (elapsed_hours / 24.0)
        if elapsed_hours > 0 else math.nan
    )

    # NEW FINITE-HORIZON COMPANION KPI:
    # Completed-case cycle time is correct as written above, but unfinished cases
    # cannot be included in completed cycle time because their completion time is
    # unknown at the horizon.
    #
    # To make their accumulated time visible, use cumulative holding cost:
    #
    #   average observed time in system
    #       = cumulative holding cost / arrived cases * 15 minutes
    #
    # Holding cost already adds +1 for each active case at each EVENT step.
    # Therefore this includes full observed time for completed cases and time accrued
    # up to the one-week cutoff for unfinished cases.
    #
    # This is NOT a replacement for true cycle time; it is a separate horizon-aware
    # metric used to avoid judging policies only on the subset that happened to finish.
    avg_observed_time_hours = math.nan
    if state.arrived_cases > 0:
        avg_observed_time_hours = (
            float(context.cumulative_cost) / state.arrived_cases
            * STEP_MINUTES / 60.0
        )

    return {
        "seed": seed,
        "arrived_cases": state.arrived_cases,
        "completed_cases": state.completed_cases,
        "unfinished_cases": mdp_obj.active_count(state),
        "rejected_arrivals_capacity": state.rejected_arrivals_capacity,
        "average_cycle_time_hours": avg_cycle_hours,
        "average_observed_time_in_system_hours": avg_observed_time_hours,
        "scheduled_resource_utilization": scheduled_utilization,
        "max_waiting_cases": state.max_waiting_cases,
        "throughput_cases_per_day": throughput_per_day,
        "episode_hours": elapsed_hours,
        "cumulative_holding_cost": float(context.cumulative_cost),
        "decisions": decisions,
    }


def kpi_rows_from_assessment(assessment) -> list[dict]:
    """
    Convert DynaPlex PolicyAssessment.stats into the same row format used by
    the existing BEP KPI summary table.

    This works for both hand-written policies and trained NNAgent policies.
    """
    stats = assessment.stats

    rows: list[dict] = []
    n = len(stats.completed_cases)

    for i in range(n):
        completed = int(stats.completed_cases[i])
        sum_cycle_steps = int(stats.sum_cycle_steps[i])
        scheduled_steps = int(stats.scheduled_resource_steps[i])
        busy_steps = int(stats.busy_resource_steps[i])
        elapsed_steps = int(stats.time_elapsed[i])

        avg_cycle_hours = math.nan
        if completed > 0:
            avg_cycle_hours = (
                sum_cycle_steps / completed
                * STEP_MINUTES / 60.0
            )

        utilization = math.nan
        if scheduled_steps > 0:
            utilization = busy_steps / scheduled_steps

        elapsed_hours = elapsed_steps * STEP_MINUTES / 60.0
        throughput_per_day = math.nan
        if elapsed_hours > 0:
            throughput_per_day = completed / (elapsed_hours / 24.0)

        # Same horizon-aware companion KPI as in episode_kpis().
        avg_observed_time_hours = math.nan
        arrived = int(stats.arrived_cases[i])
        if arrived > 0:
            avg_observed_time_hours = (
                float(stats.cumulative_cost[i]) / arrived
                * STEP_MINUTES / 60.0
            )

        rows.append(
            {
                "seed": i,
                "arrived_cases": int(stats.arrived_cases[i]),
                "completed_cases": completed,
                "unfinished_cases": int(stats.unfinished_cases[i]),
                "rejected_arrivals_capacity": int(
                    stats.rejected_arrivals_capacity[i]
                ),
                "average_cycle_time_hours": avg_cycle_hours,
                "average_observed_time_in_system_hours": avg_observed_time_hours,
                "scheduled_resource_utilization": utilization,
                "max_waiting_cases": int(stats.max_waiting_cases[i]),
                "throughput_cases_per_day": throughput_per_day,
                "episode_hours": elapsed_hours,
                "cumulative_holding_cost": float(
                    stats.cumulative_cost[i]
                ),
                "decisions": math.nan,
            }
        )

    return rows


def policy_comparer_kpi_rows(
    mdp_obj: BPIC12TaskAssignmentMDP,
    policies: dict,
    *,
    number_of_trajectories: int = 3,
    seed: int = 100,
) -> dict[str, list[dict]]:
    """
    Evaluate every policy through DynaPlex PolicyComparer using common random numbers.

    Crucially, this supports trained NNAgent policies such as PPO and returns
    the custom trajectory statistics needed for the BEP KPI table.
    """
    comparer = dp.PolicyComparer(
        mdp_obj,
        number_of_trajectories=number_of_trajectories,
        seed=seed,
    )

    rows_by_policy: dict[str, list[dict]] = {}

    for name, pol in policies.items():
        print(f"Evaluating KPI statistics for {name} ...")
        assessment = comparer.assess(pol)
        rows_by_policy[name] = kpi_rows_from_assessment(assessment)

    return rows_by_policy


def summarize_policy_rows(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """
    Return mean and sample standard deviation for the main BEP KPIs.

    Example:
        cycle time = 18.4 ± 2.1 hours

    means that the average over the tested seeds is 18.4 h and the run-to-run
    standard deviation is 2.1 h.

    The standard deviation shows how much the result changes across random seeds.
    This is important because one one-week trajectory can be unusually easy or hard.
    """

    keys = [
        "average_cycle_time_hours",
        "average_observed_time_in_system_hours",
        "scheduled_resource_utilization",
        "throughput_cases_per_day",
        "arrived_cases",
        "completed_cases",
        "unfinished_cases",
        "max_waiting_cases",
        "cumulative_holding_cost",
    ]

    summary: dict[str, tuple[float, float]] = {}

    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if not math.isnan(float(row[key]))
        ]

        if not values:
            summary[key] = (math.nan, math.nan)
            continue

        avg = sum(values) / len(values)

        if len(values) > 1:
            variance = sum((x - avg) ** 2 for x in values) / (len(values) - 1)
            sd = math.sqrt(variance)
        else:
            sd = 0.0

        summary[key] = (avg, sd)

    return summary


def print_policy_summary_table(
    title: str,
    policy_rows: dict[str, list[dict]],
) -> None:
    """
    Print a compact mean ± SD table.

    The main optimization table should contain only the policies that are meant to
    improve system performance. Calibration policies are reported separately.
    """
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)

    header = (
        f"{'Policy':22s} | "
        f"{'Cycle time (h)':22s} | "
        f"{'Obs. time incl unfinished (h)':29s} | "
        f"{'Utilization (%)':22s} | "
        f"{'Throughput/day':22s} | "
        f"{'Completed':18s} | "
        f"{'Unfinished @ 1w':18s}"
    )
    print(header)
    print("-" * len(header))

    for name, rows in policy_rows.items():
        s = summarize_policy_rows(rows)

        cycle_mean, cycle_sd = s["average_cycle_time_hours"]
        observed_mean, observed_sd = s["average_observed_time_in_system_hours"]
        util_mean, util_sd = s["scheduled_resource_utilization"]
        th_mean, th_sd = s["throughput_cases_per_day"]
        comp_mean, comp_sd = s["completed_cases"]
        unfinished_mean, unfinished_sd = s["unfinished_cases"]

        print(
            f"{name:22s} | "
            f"{cycle_mean:8.2f} ± {cycle_sd:<8.2f} | "
            f"{observed_mean:8.2f} ± {observed_sd:<8.2f}        | "
            f"{100*util_mean:8.2f} ± {100*util_sd:<8.2f} | "
            f"{th_mean:8.2f} ± {th_sd:<8.2f} | "
            f"{comp_mean:7.1f} ± {comp_sd:<7.1f} | "
            f"{unfinished_mean:7.1f} ± {unfinished_sd:<7.1f}"
        )

    print(
        "\nNote: 'Cycle time' uses completed cases only. "
        "'Obs. time incl unfinished' uses holding-cost time accumulated by all "
        "arrived cases up to the one-week horizon."
    )


def compare_baseline_policies(
    mdp_obj: BPIC12TaskAssignmentMDP,
    *,
    seeds: range = range(42, 45),
) -> None:
    """
    Compare operational policies and calibration policies separately.

    Main operational comparison:
        Random, FIFO, SPT

    Calibration diagnostic:
        HISTORICAL_WEIGHTED

    PPO is added later after training.

    Keeping the calibration policies separate is important:
    a low historical resource-match score for SPT/PPO is not automatically bad.
    Those policies may intentionally choose a different mix of FEASIBLE workers
    if that improves cycle time or throughput.

    PPO is added to the main optimization comparison after training.

    All policies use the same MDP and the same set of seeds.
    """

    operational_policies = {
        "RANDOM": RandomPolicy(mdp=mdp_obj),
        "FIFO": FIFOPolicy(mdp=mdp_obj),
        "SPT": SPTPolicy(mdp=mdp_obj),
    }

    calibration_policies = {
        "HISTORICAL_WEIGHTED": HistoricalWeightedPolicy(mdp=mdp_obj),
    }

    operational_rows: dict[str, list[dict]] = {}
    calibration_rows: dict[str, list[dict]] = {}

    for name, pol in operational_policies.items():
        print(f"\nEvaluating operational policy: {name} ...")
        operational_rows[name] = [
            episode_kpis(mdp_obj, pol, seed=s)
            for s in seeds
        ]
        print(f"Finished operational policy: {name}")

    for name, pol in calibration_policies.items():
        print(f"\nEvaluating calibration policy: {name} ...")
        calibration_rows[name] = [
            episode_kpis(mdp_obj, pol, seed=s)
            for s in seeds
        ]
        print(f"Finished calibration policy: {name}")

    print_policy_summary_table(
        "MAIN OPERATIONAL POLICY COMPARISON (mean ± standard deviation)",
        operational_rows,
    )

    print_policy_summary_table(
        "CALIBRATION POLICY DIAGNOSTICS (mean ± standard deviation)",
        calibration_rows,
    )

    print(
        "\nInterpretation:\n"
        "  - Random/FIFO/SPT are compared on operational performance.\n"
        "  - HISTORICAL_WEIGHTED remains available to test whether the\n"
        "    environment can reproduce historical resource-assignment structure.\n"
        "  - These calibration policies are not treated as candidate optimized policies."
    )



# =============================================================================
# PPO
# =============================================================================

def train_ppo(mdp_obj: BPIC12TaskAssignmentMDP):
    """
    Train PPO on the SAME MDP used by Random/FIFO/SPT.

    This is essential for a fair comparison: PPO is not given a different arrival
    process, routing model, calendar or feasibility set.

    The holding-cost objective encourages cases to leave the system quickly:

        cost per event step = number of unfinished cases

    Lower cumulative cost therefore means less total case-time in the system.

    Lower cumulative cost therefore corresponds to lower total case-time in system.
    """
    config = dp.PPOConfig(
        seed=42,
        device="cpu",
        num_envs=16,
        total_timesteps=50_000,
        num_steps=256,
        minibatch_size=128,
        lr=2.5e-4,
    )

    ppo = dp.PPO(
        mdp_obj,
        features=BPIC12Featurizer,
        config=config,
        network=dp.MLP(hidden=(128, 128)),
    )

    print("\nTraining PPO...")
    trained_policy = ppo.train()
    print("PPO training completed.")

    # DynaPlex cost comparison with common random numbers.
    comparer = dp.PolicyComparer(
        mdp_obj,
        number_of_trajectories=20,
        seed=0,
    )
    results = comparer.compare({
        "RANDOM": RandomPolicy(mdp=mdp_obj),
        "FIFO": FIFOPolicy(mdp=mdp_obj),
        "SPT": SPTPolicy(mdp=mdp_obj),
        "PPO": trained_policy,
    })

    print("\nDynaPlex cost comparison (lower is better):")
    print(results)

    # BEP-style KPI comparison.
    #
    # Important fix:
    # PPO returns an NNAgent, so we do NOT call episode_kpis()/get_action() on it.
    # Instead, all four policies are evaluated through PolicyComparer. The custom
    # BPIC12Context makes the same KPI counters available in assessment.stats.
    final_policies = {
        "RANDOM": RandomPolicy(mdp=mdp_obj),
        "FIFO": FIFOPolicy(mdp=mdp_obj),
        "SPT": SPTPolicy(mdp=mdp_obj),
        "PPO": trained_policy,
    }

    policy_rows = policy_comparer_kpi_rows(
        mdp_obj,
        final_policies,
        number_of_trajectories=3,
        seed=100,
    )

    print_policy_summary_table(
        "FINAL OPTIMIZATION COMPARISON: RANDOM / FIFO / SPT / PPO (mean ± SD)",
        policy_rows,
    )

    return trained_policy


# =============================================================================
# MAIN
# =============================================================================

def run_dynaplex_workflow(
    csv_path: Path,
    *,
    run_baselines: bool = RUN_BASELINE_POLICIES,
    baseline_seeds: range = BASELINE_SEEDS,
    run_ppo: bool = RUN_PPO,
) -> PreparedData:
    """Original v12 validation, policy evaluation and optional PPO workflow."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Put this script next to the BPIC'12 CSV "
            "or change CSV_FILE."
        )

    # -------------------------------------------------------------------------
    # PREPROCESSING / PARAMETER EXTRACTION
    # -------------------------------------------------------------------------
    # This is the data-cleaning part of the current combined file.
    # It reads financial_log.csv and derives the parameters needed by the MDP:
    # arrivals, traces, feasibility, service times and resource calendars.
    print("Cleaning BPIC'12 and deriving MDP parameters...")
    data = prepare_bpic12_data(str(csv_path))

    print("\nCleaning summary:")
    for key, value in data.cleaning_summary.items():
        print(f"  {key:30s}: {value}")

    print(f"\nSaved audit files:")
    print(f"  {CLEAN_RESOURCE_EVENTS_CSV}")
    print(f"  {CLEAN_TRACES_CSV}")

    # -------------------------------------------------------------------------
    # DYNAPLEX SIMULATION / DECISION MODEL
    # -------------------------------------------------------------------------
    # From here onward, the cleaned parameters are used to construct and run the MDP.
    mdp_obj = BPIC12TaskAssignmentMDP(data)

    print(
        "\nSimulation horizon: exactly 1 week "
        f"({MAX_EPISODE_STEPS} x {STEP_MINUTES}-minute event steps = 7 days)."
    )
    print(
        "Note: MdpCheckReport.max_steps counts internal event/action transitions, "
        "not only 15-minute clock advances."
    )

    # Static interface validation from the supplied DynaPlex tutorial pattern.
    assert_mdp(mdp_obj)

    fifo = FIFOPolicy(mdp=mdp_obj)
    assert_policy_for_mdp(mdp_obj, fifo)

    # Recommended DynaPlex model checks before expensive PPO training.
    # If using a DynaPlex version that exposes these helpers, they check seeded
    # trajectories and compiled/Python parity.
    # Choose fast development checks or the more thorough final validation.
    if QUICK_DYNAPLEX_CHECKS:
        check_seeds = 2
        check_periods = 64
        rehearse_trajectories = 2
        print(
            "\nDynaPlex validation mode: QUICK "
            "(2 check seeds / 64 periods / 2 rehearsal trajectories)"
        )
    else:
        check_seeds = 8
        check_periods = 256
        rehearse_trajectories = 4
        print(
            "\nDynaPlex validation mode: THOROUGH "
            "(8 check seeds / 256 periods / 4 rehearsal trajectories)"
        )

    if hasattr(dp, "check_mdp"):
        print("\nRunning DynaPlex model check...")
        print(
            dp.check_mdp(
                mdp_obj,
                fifo,
                seeds=check_seeds,
                periods=check_periods,
            )
        )

    # check_mdp runs the model in ordinary Python.
    # rehearse additionally compiles it with the DynaML engine and checks parity.
    if hasattr(dp, "rehearse"):
        print("\nRunning DynaPlex rehearsal...")
        dp.rehearse(
            mdp_obj,
            fifo,
            features=BPIC12Featurizer,
            trajectories=rehearse_trajectories,
        )
        print("DynaPlex rehearsal completed successfully.")

    # Main BEP comparison.
    # Set RUN_BASELINE_POLICIES = False after you have already saved/reported these
    # results and want to avoid spending time re-running them.
    if run_baselines:
        compare_baseline_policies(mdp_obj, seeds=baseline_seeds)
    else:
        print(
            "\nBaseline policy runs skipped. "
            "Random/FIFO/SPT/HISTORICAL_WEIGHTED code is still available."
        )

    if run_ppo:
        train_ppo(mdp_obj)
    else:
        print(
            "\nPPO is implemented but not started automatically. "
            "Use --ppo (or set RUN_PPO = True) after the MDP checks and baseline results look correct."
        )


    return data


# =============================================================================
# NATIVE DYNAPLEX PAIRED EVALUATION
# =============================================================================

def build_native_scenario_bank(trace_matrix, horizon, workers, paired_inputs):
    """Prepare fixed one-dimensional arrays before DynaPlex compiles the model."""
    # Pack all replication tapes into immutable-style numeric lookup arrays before compilation.
    # This function prepares inputs; it neither runs episodes nor tests their results.
    empty = np.zeros(0, dtype=np.int64)
    if paired_inputs is None:
        return empty, empty, empty, empty, 1, empty, 1
    factory, tapes = paired_inputs
    width = factory.length
    route_matrix = trace_matrix.reshape(-1, MAX_TRACE_LENGTH)
    calendars, offsets, traces, base_values = [], [], [], []
    # Example offsets [0, 2, 2, 3]: two offered cases in tick 0, none in tick
    # 1, and one in tick 2. Add the previous tapes' case counts so a case ID
    # identifies one offered arrival across the entire packed scenario bank.
    offered_total = 0
    for tape in tapes:
        assert len(tape.offsets) == horizon + 1
        calendars.append(tape.calendar_id)
        offsets.append(tape.offsets + offered_total)
        traces.append(tape.trace_ids)
        # Translate each route ID to its activity sequence. Each cell now
        # describes one offered case and one position in its route (or padding).
        acts = route_matrix[tape.trace_ids, :width]
        bases = np.zeros(acts.shape, dtype=np.int64)
        for a, cdf in enumerate(factory.base_cdf):
            mask = acts == a
            # Inverse-CDF sampling: map the stored uniform quantile to an
            # integer baseline service duration, in simulation steps.
            bases[mask] = np.searchsorted(cdf, tape.service_u[mask], side="right")
        base_values.append(bases.reshape(-1))
        offered_total += len(tape.trace_ids)
    # The worker-specific lookup is [activity, baseline steps, worker].
    # A common stride lets the DynaPlex event transition index its flat array
    # regardless of how many duration values each activity distribution has.
    stride = max(map(len, factory.scaled))
    scaled = np.ones((N_ACTIVITIES, stride, workers), dtype=np.int64)
    for a, tab in enumerate(factory.scaled):
        scaled[a, :len(tab), :] = tab
    return (np.asarray(calendars, dtype=np.int64), np.concatenate(offsets),
            np.concatenate(traces), np.concatenate(base_values), width,
            scaled.reshape(-1), stride)


@policy
@const_dataclass(slots=True)
class OldRandomPolicy:
    # Original pair-level Random rule. Rejection draws select valid pairs; repeated failure
    # falls back to the first valid action.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """v9: capped rejection sampling over the full positive action space."""
        if not self.mdp.any_assignment_valid(state):
            return 0
        for _ in range(2 * self.mdp.num_actions):
            action = 1 + context.policy_rng.choice(self.mdp.num_actions - 1)
            if self.mdp.assignment_is_valid(state, action):
                return action
        for action in range(1, self.mdp.num_actions):
            if self.mdp.assignment_is_valid(state, action):
                return action
        return 0


@policy
@const_dataclass(slots=True)
class OldSPTPolicy:
    # Original greedy rule: choose the single cheapest feasible worker/activity pair, breaking
    # equal scores by action order.
    mdp: BPIC12TaskAssignmentMDP

    def get_action(self, state: State, context: BPIC12Context) -> int:
        """v9: cheapest feasible pair, ties broken by the first action ID."""
        best_action = 0
        best_score = 10**9
        for action in range(1, self.mdp.num_actions):
            if self.mdp.assignment_is_valid(state, action):
                score = int(self.mdp.expected_service_steps[action - 1])
                if score < best_score:
                    best_action = action
                    best_score = score
        return best_action


@dataclass(init=False)
class PairedDynaPlexRunner:
    """Compiled DynaPlex driver, reusing the original MDP and policy objects."""
    mdp: Final[BPIC12TaskAssignmentMDP]
    out: Array1D[np.float64]
    old_random: Final[OldRandomPolicy]
    old_spt: Final[OldSPTPolicy]
    revised_random: Final[RandomPolicy]
    matching_spt: Final[SPTPolicy]
    fifo: Final[FIFOPolicy]
    historical: Final[HistoricalWeightedPolicy]

    def __init__(self, mdp_obj: BPIC12TaskAssignmentMDP, out: Array1D[np.float64]):
        # Bind the six policy objects to the same MDP and attach an output buffer. This
        # initializes the compiled runner once; it is not the start of an episode.
        self.mdp = mdp_obj
        self.out = out
        self.old_random = OldRandomPolicy(mdp_obj)
        self.old_spt = OldSPTPolicy(mdp_obj)
        self.revised_random = RandomPolicy(mdp_obj)
        self.matching_spt = SPTPolicy(mdp_obj)
        self.fifo = FIFOPolicy(mdp_obj)
        self.historical = HistoricalWeightedPolicy(mdp_obj)

    def run_episode(self, scenario_index: int, seed: int, policy_id: int) -> int:
        # Execute one policy on one indexed tape inside DynaPlex. Start from an empty state,
        # apply actions and events until FINAL, and write final counters for Python to convert
        # into KPIs.
        ctx = self.mdp.make_context()
        # Separate policy RNG from the tapes. All event inputs are fixed even
        # when policies draw from their private policy streams differently.
        ctx.reseed(seed, 1, policy_id, 0)
        state = self.mdp.get_initial_state(ctx)
        # Select the shared tape before the first event. A fixed calendar ID
        # prevents the ordinary legacy calendar sampler from drawing again.
        state.paired_scenario_index = scenario_index
        state.calendar_scenario = int(self.mdp.paired_calendar_ids[scenario_index])
        started_tasks = 0
        wait_steps = 0
        decisions = 0
        steps = 0
        while state.category != StateCategory.FINAL:
            assert steps < 1000000, "Episode failed to reach the finite horizon"
            # Give the native engine a periodic garbage-collection safe point.
            # This does not advance simulated time or change any episode inputs.
            if (steps & 255) == 255:
                dp_gc()
            if state.category == StateCategory.AWAIT_EVENT:
                self.mdp.modify_state_with_event(state, ctx)
            else:
                assert state.category == StateCategory.AWAIT_ACTION, "Unexpected trajectory category"
                action = 0
                if policy_id == 0:
                    action = self.old_random.get_action(state, ctx)
                elif policy_id == 1:
                    action = self.old_spt.get_action(state, ctx)
                elif policy_id == 2:
                    action = self.revised_random.get_action(state, ctx)
                elif policy_id == 3:
                    action = self.matching_spt.get_action(state, ctx)
                elif policy_id == 4:
                    action = self.fifo.get_action(state, ctx)
                else:
                    assert policy_id == 5, "Invalid paired policy ID"
                    action = self.historical.get_action(state, ctx)
                # Record waiting time before assigning, while the case is
                # still waiting. PASS does not count as a started task.
                if action > 0:
                    started_tasks += 1
                    wait_steps += self.mdp.oldest_waiting_age(state, self.mdp.decode_activity(action))
                self.mdp.modify_state_with_action(state, ctx, action)
                decisions += 1
            steps += 1
        # Compact engine-to-Python output. Slots 0–3 are case counts; slots
        # 4–8 are raw time/cost totals. The remaining slots record task waits,
        # queue size and decision counts. native_paired_kpi_row unpacks these.
        self.out[0] = float(state.arrived_cases)
        self.out[1] = float(state.completed_cases)
        self.out[2] = float(ctx.unfinished_cases)
        self.out[3] = float(state.rejected_arrivals_capacity)
        self.out[4] = float(state.sum_cycle_steps)
        self.out[5] = float(state.busy_resource_steps)
        self.out[6] = float(state.scheduled_resource_steps)
        self.out[7] = ctx.cumulative_cost
        self.out[8] = float(state.time_step)
        self.out[9] = float(started_tasks)
        self.out[10] = float(wait_steps)
        self.out[11] = float(state.max_waiting_cases)
        self.out[12] = float(decisions)
        return state.calendar_scenario


def native_paired_kpi_row(out, tape: PairedScenario, policy_id: int) -> dict:
    # Read the compiled output buffer, validate that the horizon and case totals reconcile, and
    # convert raw counters into one per-policy, per-seed KPI record.
    arrived, completed, unfinished, rejected, sum_cycles, busy, scheduled = map(int, out[:7])
    holding = float(out[7])
    periods, started, waits, max_waiting, decisions = map(int, out[8:])
    offered = len(tape.trace_ids)
    # No drain period after the cutoff: each admitted case must be either
    # completed or unfinished; rejected cases count as offered but not admitted.
    if periods != len(tape.offsets) - 1 or arrived + rejected != offered or completed + unfinished != arrived:
        raise RuntimeError(f"Native episode horizon or case accounting failed on seed {tape.seed}.")
    # Keep cycle time and observed time distinct: the former divides completed
    # case time by completions; the latter includes accrued unfinished case
    # time and divides total holding steps by all admitted cases.
    hours_per_step = STEP_MINUTES / 60.0
    return dict(
        replication_id=tape.seed, policy=PAIRED_POLICIES[policy_id],
        calendar_id=tape.calendar_id, scenario_sha256=tape.digest,
        offered=offered, admitted=arrived, rejected=rejected, completed=completed,
        unfinished=unfinished, started_tasks=started,
        observed_time_h=holding * hours_per_step / arrived if arrived else math.nan,
        cycle_time_h=sum_cycles * hours_per_step / completed if completed else math.nan,
        task_wait_h=waits * hours_per_step / started if started else math.nan,
        utilization_pct=100.0 * busy / scheduled if scheduled else math.nan,
        throughput_per_day=completed * 24.0 / (periods * hours_per_step),
        max_waiting=max_waiting, horizon_steps=periods, decisions=decisions, holding_steps=holding,
    )


if __name__ == "__main__":
    if _run_args.mode == "paired":
        run_paired_experiment(_run_args)
        raise SystemExit(0)

    legacy_seeds = BASELINE_SEEDS
    if _run_args.legacy_replications is not None:
        start = BASELINE_SEEDS.start
        step = BASELINE_SEEDS.step
        legacy_seeds = range(start, start + _run_args.legacy_replications * step, step)
    _prepared = run_dynaplex_workflow(
        _run_args.csv,
        run_baselines=RUN_BASELINE_POLICIES and not _run_args.skip_legacy_baselines,
        baseline_seeds=legacy_seeds,
        run_ppo=RUN_PPO or _run_args.ppo,
    )
    if _run_args.mode == "both":
        run_paired_experiment(_run_args, data=_prepared)
