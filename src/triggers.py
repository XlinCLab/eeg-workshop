import mne
import pandas as pd


def get_events(raw):
    # extract events and event_id
    events, default_id = mne.events_from_annotations(raw)

    # remove any repeated rows in the event array (sometimes introduced by the BIDS conversion)
    events_unique = pd.DataFrame(events).drop_duplicates().to_numpy()

    return events_unique, default_id, 


def get_item_number(events, idx: int, non_item_codes: set):
    """Iterate backwards from idx until an item code
    (a code not belong to another other known group) is found."""
    while idx > 0 and events[idx,2] in non_item_codes:
        idx -= 1
    return events[idx,2]


def get_block_number(events, idx: int, block_codes: dict):
    """Step backwards from idx to the nearest block code.
    Returns the block number (key of block_codes) and the index of the block code in events."""
    block_numbers = {code: number for number, code in block_codes.items()}
    start_sample = events[idx,0]
    while idx >= 0 and events[idx,2] not in block_numbers:
        idx -= 1
    if idx < 0:
        raise ValueError(f"No block code found before the event at sample {start_sample}")
    return block_numbers[events[idx,2]], idx


def process_triggers(raw,
                     convert = False,
                     critical_triggers: dict = None,
                     block_codes: dict = None,
                     ignore_codes: set = None,
                     ):
    """Create composite triggers including condition and item information
    Parameters:
    raw: mne Raw object
    convert: whether to convert triggers in addition to extracting them (Boolean; default: False)
    critical_triggers: dictionary of event_type: trigger mappings (required if convert=True; default: None)
    block_codes: dict of numeric block codes
    ignore_codes: set of non-condition and non-block codes
    """
    # NB: if audio files are part of study analysis, they would be handled in this step as e.g. audio file start time is a trigger anchor

    # basic input validation
    if convert and critical_triggers is None:
        raise ValueError("Must specify critical_triggers when convert = True")

    events_unique, default_id = get_events(raw)

    if convert:
        # codes that can't be item numbers: used to step back from a critical trigger to its item
        ignore_codes = ignore_codes or set()
        block_codes = block_codes or {}
        non_item_codes = set(critical_triggers.values()).union(set(block_codes.values())).union(ignore_codes)

        # create a copy of the events array to hold converted triggers
        events_converted = events_unique.copy()

        # look up condition names by trigger code
        condition_names = {code: cond for cond, code in critical_triggers.items()}

        # new event-id dict with condition/block/item combinations
        event_id_new = {}

        # convert triggers
        for idx in range(len(events_unique)):
            # get trigger info from column 3 of events
            trigger = events_unique[idx,2]

            # check if trigger is in the dict of critical triggers
            if trigger in condition_names:
                # get item info
                item = get_item_number(
                    events=events_unique,
                    idx=idx,
                    non_item_codes=non_item_codes,
                )
                # get block info
                block, block_idx = get_block_number(
                    events=events_unique,
                    idx=idx,
                    block_codes=block_codes,
                )
                # NB: items 1-3 share their codes with button presses (1, 2) and the Enter key (3)
                # and can only be disambiguated by the fact that an item code is always directly followed by the block code
                # Check that the block row index immediate follows the item code found
                if block_idx == 0 or events_unique[block_idx - 1, 2] != item:
                    raise ValueError(
                        f"Item code {item} found for trigger {trigger} at sample {events_unique[idx,0]} "
                        f"does not directly precede the block code"
                    )
                if not 0 < item < 1000:
                    raise ValueError(f"Item {item} too large (max=1000) for composite trigger recoding")
                if not 0 <= block < 10:
                    raise ValueError(f"Block {block} too large (max=10) for composite trigger recoding")

                # create composite trigger: condition code, then block (1 digit), then item (3 digits)
                # e.g. condition 201, block 1, item 96 -> 2011096
                new_trigger = trigger * 10000 + block * 1000 + item
                # insert new trigger at old location in copy of events array
                events_converted[idx,2] = new_trigger

                # name the new trigger, e.g. "MATCH_AGENT_PRONOMEN/B1/96"
                event_id_new[f"{condition_names[trigger]}/B{block}/{item}"] = new_trigger

        return events_converted, event_id_new

    else:
        # if not converting return original triggers (deduplicated) and event_id
        return events_unique, default_id


def get_trial_responses(raw,
                        critical_triggers: dict,
                        block_codes: dict,
                        question_code: int,
                        correct_code: int,
                        incorrect_code: int,
                        timeout_code: int,
                        button_codes: set = frozenset({1, 2}),
                        ) -> pd.DataFrame:
    """Return one row per question with its trial (block, item, condition), result and reaction time.

    Expected trigger sequence of a trial with a question:
        item -> block code -> critical code(s) -> question code -> button -> correct/incorrect code
    or, if no answer was given in time:
        item -> block code -> critical code(s) -> question code -> timeout code
    The reaction time (ms) is the time from question onset to the button press (empty for timeouts).
    The condition is the name of the trial's first critical trigger without its last part
    (e.g. MATCH_AGENT_PRONOMEN -> MATCH_AGENT).
    """
    events_unique, _ = get_events(raw)
    sfreq = raw.info["sfreq"]
    codes = events_unique[:, 2]
    samples = events_unique[:, 0]
    condition_names = {code: cond for cond, code in critical_triggers.items()}
    results = {correct_code: "correct", incorrect_code: "incorrect", timeout_code: "timeout"}
    block_code_set = set(block_codes.values())

    rows = []
    for q_idx in [i for i in range(len(codes)) if codes[i] == question_code]:
        # trial information: the item code directly precedes the block code
        block, block_idx = get_block_number(events_unique, q_idx, block_codes)
        if block_idx == 0:
            raise ValueError(f"No item code before the block code at sample {samples[block_idx]}")
        item = codes[block_idx - 1]
        critical = [c for c in codes[block_idx + 1:q_idx] if c in condition_names]
        if not critical:
            raise ValueError(f"No critical trigger between block code and question at sample {samples[q_idx]}")
        condition = condition_names[critical[0]].rsplit("_", 1)[0]

        # response: look forward from the question until a result code, the next question or the next trial
        button, button_sample, result = None, None, "missing"
        for j in range(q_idx + 1, len(codes)):
            if codes[j] in results:
                result = results[codes[j]]
                break
            if codes[j] == question_code or codes[j] in block_code_set:
                break
            if codes[j] in button_codes and button is None:
                button, button_sample = codes[j], samples[j]

        rows.append({
            "question": len(rows) + 1,
            "block": block,
            "item": item,
            "condition": condition,
            "result": result,
            "button": button,
            "rt_ms": None if button_sample is None else round((button_sample - samples[q_idx]) / sfreq * 1000),
            "question_onset_s": round(samples[q_idx] / sfreq, 3),
        })

    return pd.DataFrame(rows).astype({"button": "Int64", "rt_ms": "Int64"})


def evaluate_responses(trial_responses: pd.DataFrame) -> dict[str, int]:
    """Count correctly answered, incorrectly answered, timed out and missing responses
    in the per-question table returned by get_trial_responses."""
    counts = trial_responses["result"].value_counts()
    return {result: int(counts.get(result, 0)) for result in ["correct", "incorrect", "timeout", "missing"]}
