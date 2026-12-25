from pydantic import BaseModel, Field
from graphlib import TopologicalSorter
from agent_demo import tools

SYSTEM_PROMPT = """
- 最多生成五个子任务。
- 每个子任务应具有明确目标。
- 考虑子任务之间的依赖关系。
- 根据现有工具能力规划，不虚构工具。
- 只返回 JSON，不执行任务。"""
system_message = {"role": "system", "content": SYSTEM_PROMPT}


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
        tools=tools,
        tool_choice="auto",
    )
    message = response.choice[0].message
    return message


def validate_plan(plan: Plan) -> None:
    valid_args = Plan.model_validate_json(plan)
    return Plan(**valid_args.model_dump())
