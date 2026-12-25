from pydantic import BaseModel, Field
from graphlib import TopologicalSorter
from agent_demo import tools
import json

SYSTEM_PROMPT = """
- 最多生成五个子任务。
- 每个子任务应具有明确目标。
- 考虑子任务之间的依赖关系。
- 根据现有工具能力规划，不虚构工具。
- 只返回 JSON，不执行任务。\n\n"""
system_message = {"role": "system", "content": SYSTEM_PROMPT + json.dumps(tools)}


class PlanStep(BaseModel):
    id: int = Field(ge=1)
    task: str = Field(min_length=1)
    dependencies: list[int] = Field(default_factory=list)


class Plan(BaseModel):
    steps: list[PlanStep] = Field(min_length=1, max_length=6)


def create_plan(question: str, client, model: str) -> Plan:
    messages = [system_message, {"role": "user", "content": question}]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tool_choice="none",
    )
    message = response.choices[0].message

    plan = Plan.model_validate_json(message.content)
    validate_plan(plan)

    return plan


def validate_plan(plan: Plan) -> None:
    ids = [step.id for step in plan.steps]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate step ID")

    graph = {step.id: step.dependencies for step in plan.steps}

    for dependencies in graph.values():
        for dependency in dependencies:
            if dependency not in graph:
                raise ValueError("Unknown dependency")

    list(TopologicalSorter(graph).static_order())
