import mne
import pandas as pd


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
    ignore_codes = ignore_codes or set()
    block_codes = block_codes or {}
    non_item_codes = set(critical_triggers.values()).union(set(block_codes.values())).union(ignore_codes)

    # extract events and event_id
    events, default_id = mne.events_from_annotations(raw)

    # remove any repeated rows in the event array (sometimes introduced by the BIDS conversion)
    events_unique = pd.DataFrame(events).drop_duplicates().to_numpy()

    if convert:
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

