import mne
import pandas as pd

def process_triggers(raw, convert = False, critical_triggers = None, item_position = None):
    """Create composite triggers including condition and item information
    Parameters:
    raw: mne Raw object
    convert: whether to convert triggers in addition to extracting them (Boolean; default: False)
    critical_triggers: dictionary of event_type: trigger mappings (required if convert=True; default: None)
    item_position: int specifying the position of the item trigger relative to the critical trigger (required if convert=True; default: None)
    """
    # NB: if audio files are part of study analysis, they would be handled in this step as e.g. audio file start time is a trigger anchor

    # basic input validation
    if convert and None in (critical_triggers, item_position):
        raise ValueError("Must specify critical_triggers and item_position when convert = True")

    # extract events and event_id
    events, default_id = mne.events_from_annotations(raw)

    # remove any repeated rows in the event array (sometimes introduced by the BIDS conversion)
    events_unique = pd.DataFrame(events).drop_duplicates().to_numpy()

    if convert:
        # create a copy of the events array to hold converted triggers
        events_converted = events_unique.copy()

        # convert triggers
        for x in range(len(events_unique)):
            # get trigger info from column 3 of events
            trigger = events_unique[x,2]

            # check if trigger is in the dict of critical triggers
            if trigger in critical_triggers.values():
                # get item info
                item = events_unique[x + item_position,2]
                # create composite trigger; adapt to your study!
                new_trigger = (trigger-106)*1000 + item
                # insert new trigger at old location in copy of events array
                events_converted[x,2] = new_trigger

        # create new event-id dict with cond + item combinations
        event_id_new = {}

        for cond in critical_triggers:
            for item in range(1,200):
                event_key = cond + '/' + str(item)
                # again, adapt to your study!
                event_val = (critical_triggers[cond]-106)*1000 + item
                # only add to new dict if actually present for the current participant
                if event_val in events_converted[:,2]:
                    event_id_new[event_key] = event_val
    
        return events_converted, event_id_new

    else:
        # if not converting return original triggers (deduplicated) and event_id
        return events_unique, default_id

