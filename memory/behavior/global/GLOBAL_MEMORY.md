# Lessons from manipulation attempts

**A retreat can be undone at the next handoff.** After a free wrist cleared an unwanted control, several successful waypoints for the other arm left the first wrist beside the control. The next whole-body block activated it. Before resuming the policy, inspect both wrists, the control state and the intended item. If clearance has been lost, restore it along a visible free path. Reassess from a fresh observation whenever the base moves.

**A reached waypoint can leave the item out of reach.** An arm advanced toward a distant item until IK repeatedly failed, while the item stayed on its support. Compare wrist-to-item distance after motion and check whether the base-to-item geometry changed. Save short corrections for a reachable contact surface. An IK failure applies to the tested pose and wrist orientation.

**An initial lift can end in a slip.** Closed fingers, a rising item and a close wrist preceded a drop back onto the support during transport. Compare the item with its support and the carrying wrist across successive actions. If the item descends and the wrist moves away, return to acquisition at its observed pose. If they remain together while approaching the destination, preserve the hold. A fillable region locates the interior; use a visible rim or side to approach a grasp.

**At a closed destination, identify the opening part.** A nearby power control can have a measured pose even when the handle is unlocalized. Use the free hand for a reachable handle or door edge. Verify the opening and that the released item stays inside before activating the device.

## Turning on a radio

Query `view_env_state(category="radio")` for the toggle marker and its current state. Let the VLA approach while the free wrist is closing the gap. If it repeatedly hovers beside a reachable switch, use one short `move_to` to line up that wrist with the visible contact surface. Keep a supporting hand in place. After a confirmed arrival, give the VLA one block for contact. Check `toggled_on` or the native success signal. If the switch stays off, use the new wrist view to reassess the approach direction. After `ik_failed`, let the VLA reposition, then measure the marker again before another correction.

## Making microwave popcorn

Locate the bag on the counter with `view_env_state(category="popcorn_bag")`. Let the VLA grasp a visible edge and lift. Confirm the bag clears its support and follows the same wrist through the next motion. If it slips, reacquire it where it landed. If a wrist drifts onto the microwave power control while the bag is on the counter, clear the free wrist and return attention to the bag.

With a secure hold, use the free hand at the visible door handle or edge if the door is closed. Check `view_env_state(category="microwave")` for `open`. Carry the bag across the open doorway, release it, and check that it stays in the cavity as the wrist withdraws. Close the door, verify `open=false`, then operate the power control. Check `toggled_on` and allow heating to progress. The goal is cooked popcorn inside the bag. Check the visible contents when possible and use the native task result to confirm completion.
