"""Deterministic TODO-list memory used by the language planner.

The language model proposes a checklist and later edits to it. This module is
the authority that validates and applies those edits.
"""

from dataclasses import dataclass

from .json_utils import JsonObjectError, decode_json_object


DEFAULT_MAX_TODO_ITEMS = 12


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def pending(content):
    return {"content": content, "status": "pending", "result": ""}


def _check_limit(max_items):
    if type(max_items) is not int or max_items < 1:
        raise ValueError("max_items must be a positive integer")


@dataclass
class InitialPlan:
    tasks: list
    valid: bool = True
    error: str = ""


def _fallback_plan(instruction, error):
    task = clean_text(instruction) or "Complete the navigation task"
    if task.casefold().startswith(
        ("find ", "locate ", "reach ", "go ", "navigate ", "walk ", "move ")
    ):
        content = task
    else:
        content = "Follow instruction: " + task
    return InitialPlan(tasks=[pending(content)], valid=False, error=error)


def parse_initial_plan(text, instruction, max_items=DEFAULT_MAX_TODO_ITEMS):
    """Parse the initial TODO plan and force all new items to be pending."""
    _check_limit(max_items)
    try:
        reply = decode_json_object(text)
    except JsonObjectError:
        return _fallback_plan(instruction, "invalid_json")

    todos = reply.get("todos")
    if not isinstance(todos, list):
        return _fallback_plan(instruction, "invalid_todos")

    tasks = []
    for item in todos:
        if not isinstance(item, dict):
            continue
        content = clean_text(item.get("content"))
        if not content or content.casefold() in {"none", "null"}:
            continue
        tasks.append(pending(content))
        if len(tasks) == max_items:
            break
    if not tasks:
        return _fallback_plan(instruction, "empty_todos")
    return InitialPlan(tasks=tasks)


def apply_todo_updates(tasks, updates, max_items=DEFAULT_MAX_TODO_ITEMS):
    """Return a validated copy of *tasks* after applying proposed edits."""
    _check_limit(max_items)
    state = []
    for item in tasks if isinstance(tasks, list) else []:
        if not isinstance(item, dict):
            continue
        content = clean_text(item.get("content"))
        if not content:
            continue
        result = clean_text(item.get("result"))
        if item.get("status") == "completed" and result:
            state.append({"content": content, "status": "completed", "result": result})
        else:
            state.append(pending(content))
        if len(state) == max_items:
            break

    if not isinstance(updates, (list, tuple)):
        return state
    for update in updates:
        if not isinstance(update, dict):
            continue
        op = update.get("op", "update")

        if op in ("add", "insert"):
            if len(state) >= max_items:
                continue
            content = clean_text(update.get("content"))
            if not content:
                continue
            index = update.get("index")
            if index is None:
                index = len(state)
            if type(index) is not int or not 0 <= index <= len(state):
                continue
            result = clean_text(update.get("result"))
            status = (
                "completed"
                if update.get("status") == "completed" and result
                else "pending"
            )
            state.insert(index, {
                "content": content,
                "status": status,
                "result": result if status == "completed" else "",
            })
            continue

        index = update.get("index")
        if type(index) is not int or not 0 <= index < len(state):
            continue
        if op == "remove":
            state.pop(index)
            continue
        if op == "rewrite":
            if state[index]["status"] != "pending":
                continue
            content = clean_text(update.get("content"))
            if content:
                state[index] = pending(content)
            continue
        if op != "update":
            continue

        status = update.get("status")
        result = clean_text(update.get("result"))
        if status == "completed":
            if result:
                state[index] = {
                    "content": state[index]["content"],
                    "status": "completed",
                    "result": result,
                }
            else:
                # A completion claim without concrete observation is rolled back.
                state[index] = pending(state[index]["content"])
        elif status == "pending":
            state[index] = pending(state[index]["content"])
        elif result and state[index]["status"] == "completed":
            state[index]["result"] = result
    return state
