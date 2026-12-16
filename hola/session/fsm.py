"""
General-purpose workflow FSM for session management.
"""

from enum import Enum
from flying_state_machines import AsyncFSM, AsyncTransition


class WorkflowState(str, Enum):
    """States for the workflow FSM."""
    INIT = "INIT"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    REVIEWING_TASK = "REVIEWING_TASK"
    REVIEWING = "REVIEWING"
    DONE = "DONE"
    AGENT = "AGENT"


class WorkflowEvent(str, Enum):
    """Events for the workflow FSM."""
    START = "START"
    CONTINUE = "CONTINUE"
    EXECUTE = "EXECUTE"
    REVIEW_TASK = "REVIEW_TASK"
    REVIEW = "REVIEW"
    REJECT = "REJECT"
    ACCEPT = "ACCEPT"
    START_AGENT = "START_AGENT"
    END = "END"


class WorkflowFSM(AsyncFSM):
    """General-purpose workflow FSM with planning, execution, and
        review phases.
    """
    initial_state = WorkflowState.INIT
    rules = set([
        # traditional tool-turn agent
        AsyncTransition(
            WorkflowState.INIT, WorkflowEvent.START_AGENT, WorkflowState.AGENT
        ),
        AsyncTransition(
            WorkflowState.AGENT, WorkflowEvent.CONTINUE, WorkflowState.AGENT
        ),
        AsyncTransition(
            WorkflowState.AGENT, WorkflowEvent.END, WorkflowState.DONE
        ),
        # multi-phase workflow
        AsyncTransition(
            WorkflowState.INIT, WorkflowEvent.START, WorkflowState.PLANNING
        ),
        AsyncTransition(
            WorkflowState.PLANNING, WorkflowEvent.CONTINUE, WorkflowState.PLANNING
        ),
        AsyncTransition(
            WorkflowState.PLANNING, WorkflowEvent.EXECUTE, WorkflowState.EXECUTING
        ),
        AsyncTransition(
            WorkflowState.EXECUTING, WorkflowEvent.CONTINUE, WorkflowState.EXECUTING
        ),
        AsyncTransition(
            WorkflowState.EXECUTING,
            WorkflowEvent.REVIEW_TASK,
            WorkflowState.REVIEWING_TASK
        ),
        AsyncTransition(
            WorkflowState.REVIEWING_TASK,
            WorkflowEvent.REJECT,
            WorkflowState.PLANNING
        ),
        AsyncTransition(
            WorkflowState.REVIEWING_TASK,
            WorkflowEvent.ACCEPT,
            WorkflowState.EXECUTING
        ),
        AsyncTransition(
            WorkflowState.EXECUTING, WorkflowEvent.REVIEW, WorkflowState.REVIEWING
        ),
        AsyncTransition(
            WorkflowState.REVIEWING, WorkflowEvent.CONTINUE, WorkflowState.REVIEWING
        ),
        AsyncTransition(
            WorkflowState.REVIEWING, WorkflowEvent.REJECT, WorkflowState.PLANNING
        ),
        AsyncTransition(
            WorkflowState.REVIEWING, WorkflowEvent.ACCEPT, WorkflowState.DONE
        ),
    ])
