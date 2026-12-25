from pydantic import BaseModel, Field
from graphlib import TopologicalSorter
from agent_demo import tools, AgentContext, run_agent
import json

SYSTEM_PROMPT = """
- 最多生成6个子任务。
- 每个子任务应具有明确目标。
- 考虑子任务之间的依赖关系。
- 根据现有工具能力规划，不虚构工具。
- 只返回 JSON，不执行任务。
- json输出格式：
{
  "steps": [
    {
      "id": 1,
      "task": "检索 Transformer 论文",
      "dependencies": []
    },
    {
      "id": 2,
      "task": "检索 Mamba 论文",
      "dependencies": []
    },
    {
      "id": 3,
      "task": "分析 Transformer 核心机制",
      "dependencies": [1]
    },
    {
      "id": 4,
      "task": "分析 Mamba 核心机制",
      "dependencies": [2]
    },
    {
      "id": 5,
      "task": "对比两者的计算复杂度",
      "dependencies": [3, 4]
    },
    {
      "id": 6,
      "task": "生成最终报告",
      "dependencies": [3, 4, 5]
    }
  ]
}\n\n"""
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


def execute_plan(
    plan: Plan,
    question: str,
    client,
    model: str,
    context: AgentContext,
    previous_results: list[dict] | None = None,
) -> dict:

    validate_plan(plan)

    graph = {step.id: step.dependencies for step in plan.steps}

    order = list(TopologicalSorter(graph).static_order())

    steps_by_id = {step.id: step for step in plan.steps}

    statuses = {step.id: "pending" for step in plan.steps}

    results = {}

    for step_id in order:

        step = steps_by_id[step_id]

        # 检查前置依赖
        if not all(statuses[dep] == "completed" for dep in step.dependencies):
            statuses[step_id] = "blocked"
            continue

        statuses[step_id] = "running"

        # 获取前置任务的执行结果
        dependency_results = {dep: results[dep] for dep in step.dependencies}

        task_input = {
            "original_question": question,
            "current_task": step.task,
            "dependency_results": dependency_results,
            "previous_results": previous_results or [],
        }

        messages = [
            {
                "role": "user",
                "content": (
                    "请仅完成当前子任务，参考前置任务的结果。\n"
                    + json.dumps(task_input, ensure_ascii=False)
                ),
            }
        ]

        # 复用已有 Agent
        result = run_agent(
            messages=messages,
            client=client,
            model=model,
            context=context,
        )

        # 保存子任务结果
        results[step_id] = result.answer

        if result.status == "completed":
            statuses[step_id] = "completed"
        else:
            statuses[step_id] = "failed"

    return {
        "statuses": statuses,
        "results": results,
    }


def replan(
    question: str,
    plan: Plan,
    execution: dict,
    client,
    model: str,
) -> Plan:

    task_history = []

    for step in plan.steps:
        task_history.append(
            {
                "id": step.id,
                "task": step.task,
                "status": execution["statuses"][step.id],
                "result": execution["results"].get(step.id),
            }
        )

    replan_input = {
        "original_question": question,
        "task_history": task_history,
    }

    prompt = (
        "根据以下任务的执行情况重新规划剩余任务。\n"
        "复用已经完成的任务结果，不要无意义地重复执行。\n"
        "尝试调整失败任务的执行策略。\n"
        "新计划中的依赖只能引用新计划中的任务ID。\n\n"
        + json.dumps(replan_input, ensure_ascii=False)
    )

    return create_plan(prompt, client, model)


def run_planned_agent(question, client, model, context):

    plan = create_plan(question, client, model)

    history = []
    completed_results = []

    # 最多执行两份计划，即允许重新规划一次
    for attempt in range(2):

        execution = execute_plan(
            plan=plan,
            question=question,
            client=client,
            model=model,
            context=context,
            previous_results=completed_results,
        )

        history.append(
            {
                "plan": plan.model_dump(),
                "execution": execution,
            }
        )

        # 保存已完成任务的结果
        for step in plan.steps:
            if execution["statuses"][step.id] == "completed":
                completed_results.append(
                    {
                        "task": step.task,
                        "result": execution["results"][step.id],
                    }
                )

        if all(status == "completed" for status in execution["statuses"].values()):
            return {
                "status": "completed",
                "results": completed_results,
                "history": history,
            }

        if attempt == 0:
            plan = replan(question, plan, execution, client, model)

    return {
        "status": "partial",
        "results": completed_results,
        "history": history,
    }
