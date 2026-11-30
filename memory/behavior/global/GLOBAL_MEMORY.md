# Lessons from manipulation attempts

**Choose the next observable change.** For a switch task, line up a free hand, use the VLA for contact and check the switch state. For a loading task, first confirm the item follows the hand, then that it stays inside after release. Operate the device once the required loading and closure are visible. Advance on the observed change.

**Catch an early reach before contact.** While a prerequisite is unfinished, compare both wrists to the intended item and to any control in their path across action blocks. If a wrist keeps closing on that control while the item stays put and its grasp is no closer, reassess before issuing another block. A sideways waypoint once activated the device. Withdraw along a visible path away from the control and verify clearance actually grew. If the policy returns to the panel, use a free hand to align with the item when it is reachable. For a distant item, record that the base still needs to approach and look for a decrease in base-to-item distance.

**A reached waypoint can leave the item out of reach.** Compare the selected wrist's gap to the same part across observations. If successive waypoints undo each other's progress and the object state stays unchanged, let the whole-body policy change the approach. After a zero-action IK failure, another observation at the same step adds no new geometry.

**An initial lift can end in a slip.** Closed fingers, a rising item and a close wrist preceded a drop back onto the support during transport. Compare the item with its support and the carrying wrist across successive actions. If the item descends and the wrist moves away, return to acquisition at its observed pose. If they remain together while approaching the destination, preserve the hold. A fillable region locates the interior; use a visible rim or side to approach a grasp.

**At a closed destination, identify the opening part.** A nearby power control can have a measured pose even when the handle is unlocalized. Use the free hand for a reachable handle or door edge. Verify the opening and that the released item stays inside before activating the device.

## Turning on a radio

Query `view_env_state(category="radio")` for the toggle marker and its state. Let the VLA approach while the gap closes. If a wrist repeatedly hovers beside a reachable switch, use one short `move_to` to align the fingers with the contact surface. Keep a supporting hand in place. Compare the same wrist's distance to the marker before and after. Once the fingers are lined up beside the switch in the wrist view, give the VLA one block to press it and check `toggled_on`. If the fingers are still far away or IK failed, let the VLA change the approach and remeasure before another correction.

## Making microwave popcorn

Locate the bag with `view_env_state(category="popcorn_bag")`. While it is on the counter, track its grasp edge with a free wrist. If the other wrist keeps approaching the microwave button, check its clearance before either motion tool runs again. Resume the grasp from a pose where the bag is accessible and the button is clear. The bag should rise with the same wrist and stay with it on the next motion. If it slips, reacquire it where it landed.

With a secure hold, use the free hand at the visible door handle or edge if the door is closed. Check `view_env_state(category="microwave")` for `open`. Carry the bag across the open doorway, release it, and check that it stays in the cavity as the wrist withdraws. Close the door, verify `open=false`, then operate the power control. Check `toggled_on` and allow heating to progress. The goal is cooked popcorn inside the bag. Check the visible contents when possible and use the native task result to confirm completion.
