import pytest

from workflow import ResearchTask, StateMachine, TaskStatus


def test_legal_state_transition():
    task = ResearchTask(id="task_1", title="A", objective="A")
    machine = StateMachine()

    machine.transition(task, TaskStatus.READY)
    machine.transition(task, TaskStatus.RUNNING)
    machine.transition(task, TaskStatus.SUCCESS)

    assert task.status == TaskStatus.SUCCESS


def test_illegal_state_transition():
    task = ResearchTask(id="task_1", title="A", objective="A")
    machine = StateMachine()

    with pytest.raises(ValueError):
        machine.transition(task, TaskStatus.RUNNING)

