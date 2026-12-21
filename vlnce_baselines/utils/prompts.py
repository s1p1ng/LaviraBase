
LA_PROMPT_BACKTRACK = """Based on the navigation history and current 4-directional views, decide the next action:

Available waypoints for backtracking:
{waypoint_list}

Choose one of these actions:
1. navigate to forward - continue straight ahead
2. navigate to left - turn left and go forward  
3. navigate to right - turn right and go forward
4. navigate to behind - turn around and go forward
5. backtrack to <waypoint_id> - return to a previous waypoint

Response format (JSON):
{{
    "progress_analysis": "<assessment of current progress toward instruction completion>",
    "reasoning": "<explanation of chosen action>",
    "action": "navigate to forward|left|right|behind" or "backtrack to <waypoint_id>",
}}

Guidelines:
- Consider instruction completion progress
- Backtrack only if current path seems unproductive or dead-end
- Choose direction that best advances toward goal
"""

LA_PROMPT_NO_BACKTRACK = f"""Based on the navigation history and current 4-directional views, decide the next navigation direction:

Choose the best direction:
1. navigate to forward - continue straight ahead
2. navigate to left - turn left and go forward
3. navigate to right - turn right and go forward  
4. navigate to behind - turn around and go forward

Response format (JSON):
{{
    "progress_analysis": "<assessment of current progress toward instruction completion>",
    "reasoning": "<explanation of chosen direction>",
    "action": "navigate to forward|left|right|behind",
}}

Guidelines:
- Consider instruction completion progress
- Choose direction that best advances toward goal
- Look for relevant objects and clear paths
"""


VA_PROMPT = """Navigation Task: "{instruction}"

Current situation:
- Step: {current_step}
- Image size: {width}x{height} pixels{visited_targets_str}{progress_info}

Your task:
1. Analyze at what stage the current instruction has been completed and what should be done next
2. Identify the most relevant target object/area for what you should do next. Specify ONLY ONE. And it should not be too close to you.
3. Decide if the robot should STOP (if task is completed or very close to final goal)

Response format (JSON):
{{
    "progress": "<assessment of how close to completing the instruction>",
    "reasoning": "<brief explanation of decision>",
    "action": "NAVIGATE" or "STOP",
    "bbox_2d": [x1, y1, x2, y2],
    "target": "<description of target object>"
}}

Guidelines:
- If you see the final destination mentioned in instruction, consider STOP action
- If already very close to the goal object, choose STOP
- If still need to navigate, choose NAVIGATE and provide bounding box of next target
- Target description should be specific and clear
- Consider the instruction completion progress based on visited targets
- Use the progress analysis to inform your decision"""


LA_TODO_GENERATOR_PROMPT = """You are the high-level planner for a navigation robot.

Instruction: "{instruction}"

Create a short ordered checklist of concrete subgoals needed to complete the instruction.
Use at most {max_items} items. Every item must start as pending.
Do not claim that anything has already been observed.

Return ONLY this JSON object:
{{
    "todos": [
        {{"content": "<short, verifiable subgoal>", "status": "pending"}}
    ]
}}
"""


LA_TODO_UPDATE_GUIDANCE = """

Current TODO plan:
{todo_list}

Before selecting the action, review the plan against the observations and include
"todo_updates" in the same JSON response. Use only these operations:
- Mark an item completed only when you can give a concrete observed result:
  {{"index": 0, "status": "completed", "result": "<visual evidence>"}}
- Return an item to pending:
  {{"index": 0, "status": "pending"}}
- Rewrite a pending item:
  {{"op": "rewrite", "index": 0, "content": "<refined subgoal>"}}
- Add a newly discovered subgoal:
  {{"op": "add", "content": "<new subgoal>", "status": "pending"}}
- Insert a pending item or remove a pending item (completed evidence is retained):
  {{"op": "insert", "index": 0, "content": "<subgoal>"}}
  {{"op": "remove", "index": 0}}

Use [] when no edit is needed. A completion without a concrete result will be
rejected. TODO status never overrides the instruction when choosing the action.
Indices are zero-based and each edit uses the list produced by preceding edits.
New items always start pending. Keep content under 512 characters and results
under 1024 characters. These are model-reported observations, not independent verification.
"""


LA_PROMPT_BACKTRACK_REPLAN = """You have physically returned to a previous waypoint for a
second-chance language-planning decision.

Instruction: "{instruction}"

The previous choice from this waypoint was: {previous_action}
The path taken after that choice did not make progress and has now been abandoned.
Its images and navigation records are included below.

Current 4-directional views at this waypoint are also included. Re-evaluate the
failed path and the current views, then choose the best next direction:
1. navigate to forward - continue straight ahead
2. navigate to left - turn left and go forward
3. navigate to right - turn right and go forward
4. navigate to behind - turn around and go forward

Do not repeat the previous failed direction unless the new observations clearly
show that it is now the only reasonable option.

Response format (JSON):
{{
    "progress_analysis": "<what the failed path teaches us>",
    "reasoning": "<why the new direction is preferable>",
    "action": "navigate to left"
}}

The action must be exactly "navigate to forward", "navigate to left",
"navigate to right", or "navigate to behind". Return ONLY valid JSON.
"""


# The original prompt templates above remain available for the legacy baseline.
LA_PROMPT_STRUCTURED = """Use the navigation instruction, history and current
four-directional views to choose exactly one high-level action.

Valid navigation actions are "navigate to forward", "navigate to left",
"navigate to right", and "navigate to behind".
{backtrack_options}
Choose only from these actions. STOP is handled by the separate visual policy.
Do not infer traversability merely from a direction name; use the actual views.

Return ONLY one valid JSON object, with no trailing commas or alternatives:
{{
    "progress_analysis": "<observed progress>",
    "reasoning": "<why this action helps>",
    "action": "navigate to forward"
}}
"""

LA_RETRY_GUIDANCE = """The previous reply was rejected ({error}). Return one valid
JSON object using the schema and allowed actions in the task above. Do not
invent a waypoint, STOP action, or observations. No markdown or trailing commas.
"""
