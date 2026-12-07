"""
ReAct：简言之就是边想边做，讲思考、行动、观察放进一个循环♻️
Plan-and-Execute：是先规划、后执行，先由一个planner生成完整的步骤列表，再由Execute逐步执行
实现：

1、手写ReAct循环
2、3个工具：read_file、calculator、search_docs
3、Pydantic校验 + 错误回传
4、四道终止条件：步数/时间/预算/重复
5、优雅降级：返回partial + 原因
6、Teace：JSONL记录每步
7、≥5个测试（覆盖错误路径、mock模型）
"""

import os, time, json
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# ================1.加载环境变量，配置参数=======================
load_dotenv("./config.env")
api_key = os.getenv('DEEPSEEK_API_KEY')
base_url = os.getenv('base_url')
MODEL_NAME = 'deepseek-v4.1-flash-1017'
DEFAULT_MAX_STEP = 8
DEFAULT_BUDGET = 0.5
DEFAULT_SECONDS = 30
COST_PER_TURN = 0.02
if not api_key:
    raise RuntimeError("缺少正确的api密钥，请补充")


# ============工具参数 Pydantic模型=============
class CalculatorArgs(BaseModel):
    expr: str


class ReadFileArgs(BaseModel):
    path: str


class SearchDocsArgs(BaseModel):
    query: str


# =============工具实现=============================
def calculator_tool(args: CalculatorArgs) -> Dict[str, Any]:
    try:
        #生成禁止直接eval
        return {"result": eval(args.expr)}
    except Exception as e:
        return {"error": f"calc error:{str(e)}"}


def read_file_tool(args: ReadFileArgs) -> Dict[str, Any]:
    p = Path(args.path)
    if not p.exists():
        return {"error": "file not found"}
    return {"content": p.read_text(encoding="utf-8")}


# 内存文档库，模拟知识库
DOC_DB = {
    "react": "ReAct agent: Thought -> Action -> Observation loop",
    "pydantic": "Pydantic is used for data validation"
}


def search_docs_tool(args: SearchDocsArgs) -> Dict[str, Any]:
    q = args.query.lower()
    hits = [v for k, v in DOC_DB.items() if q in k or q in v.lower()]
    return {"hits": hits}


TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "calculator": {
        "args_model": CalculatorArgs,
        "func": calculator_tool,
        "json_schema": CalculatorArgs.model_json_schema()
    },
    "read_file": {
        "args_model": ReadFileArgs,
        "func": read_file_tool,
        "json_schema": ReadFileArgs.model_json_schema()
    },
    "search_docs": {
        "args_model": SearchDocsArgs,
        "func": search_docs_tool,
        "json_schema": SearchDocsArgs.model_json_schema()
    }
}


# 组装function schema
def build_function_defs() -> list[Dict]:
    funcs = []
    for name, info in TOOL_REGISTRY.items():
        funcs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"tool {name}",
                "parameters": info["json_schema"]
            }
        })
    return funcs


# ===================Agent 状态、Trace、停止判断=========================
class AgentState(BaseModel):
    task: str
    messages: List[Dict[str, Any]]
    step: int = 0
    start_ts: float
    budget: float
    cost_so_far: float = 0.0
    max_step: int
    max_seconds: int
    seen_actions: List[Dict[str, Any]] = []


class StopSignal(BaseModel):
    stop: bool
    reason: str
    partial: Optional[str] = None


def append_trace(trace_path: str, step_data: Dict):
    with open(trace_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(step_data, ensure_ascii=False) + "\n")


def check_stop_conditions(state: AgentState, latest_action: Optional[Dict]) -> StopSignal:
    # 1 步数
    if state.step >= state.max_step:
        return StopSignal(stop=True, reason="max_step_reached",
                          partial=f"steps exhausted, history: {state.messages[-3:]}")
    # 2 超时
    if time.time() - state.start_ts > state.max_seconds:
        return StopSignal(stop=True, reason="time_exceeded", partial="time limit reached")
    # 3 预算
    if state.cost_so_far >= state.budget:
        return StopSignal(stop=True, reason="budget_exceeded", partial="budget ran out")
    # 4 重复动作拦截
    if latest_action and latest_action in state.seen_actions:
        return StopSignal(stop=True, reason="duplicate_action", partial="duplicate tool call, avoid infinite loop")
    return StopSignal(stop=False, reason="continue")


# =============================调用封装==================
client = OpenAI(api_key=api_key,base_url= base_url)


def call_llm(messages: List[Dict], tools: list[Dict]) -> Any:
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    return resp.choices[0].message


# ===============ReAct核心循环===============
def run_react_agent(
        task: str,
        trace_file: str = "trace.jsonl",
        max_step=DEFAULT_MAX_STEP,
        budget: float = DEFAULT_BUDGET,
        max_seconds: int = DEFAULT_SECONDS
) -> Dict[str, Any]:
    Path(trace_file).unlink(missing_ok=True)
    tools = build_function_defs()

    state = AgentState(
        task=task,
        messages=[{"role": "user", "content": task}],
        start_ts=time.time(),
        max_step=max_step,
        budget=budget,
        max_seconds=max_seconds
    )
    while True:
        state.step += 1
        llm_msg = call_llm(state.messages, tools)

        # 分支A:直接返回最终答案
        if not llm_msg.tool_calls:
            final_ans = llm_msg.content
            append_trace(trace_file, {
                "step": state.step,
                "type": "final_answer",
                "content": final_ans
            })
            return {"result": final_ans, "reason": "completed"}

        tool_calls = llm_msg.tool_calls or []
        # 分支B:模型请求工具调用
        for tool_call in tool_calls:
            fn_name = tool_call.function.name
            try:
                raw_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as e:
                obs = {"error":f"tool args json decode failed:{str(e)}"}
                state.messages.append({
                    "role":"assistant",
                    "tool_calls":[tool_call.model_dump()]
                })
                state.messages.append({
                    "role":"tool",
                    "tool_call_id":tool_call.id,
                    "content":json.dumps(obs,ensure_ascii=False)
                })
                append_trace(trace_file,{
                    "step": state.step,
                    "type": "tool_call",
                    "action": {"tool": fn_name},
                    "observation": obs
                })
                continue
            action = {"tool": fn_name, "args": raw_args}
            stop_sig = check_stop_conditions(state, action)
            if stop_sig.stop:
                append_trace(trace_file, {
                    "step": state.step,
                    "type": "stop",
                    "reason": stop_sig.reason,
                    "partial": stop_sig.partial
                })
                return {"partial": stop_sig.partial, "reason": stop_sig.reason}
            # Pydantic校验参数
            if fn_name not in TOOL_REGISTRY:
                obs = {"error":f"unknown tool:{fn_name}"}
            else:
                tool_info = TOOL_REGISTRY[fn_name]
                try:
                    valid_args = tool_info['args_model'](**raw_args)
                    obs = tool_info["func"](valid_args)
                    state.seen_actions.append(action)
                    state.cost_so_far += COST_PER_TURN
                except ValidationError as e:
                    obs = {"validation_error": e.errors()}
            # 把tool_call和工具结果回填消息链
            state.messages.append({
                "role": "assistant",
                "tool_calls": [tool_call.model_dump()]
            })
            state.messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(obs, ensure_ascii=False)
            })
            append_trace(trace_file, {
                "step": state.step,
                "type": "tool_call",
                "action": action,
                "observation": obs,
                "cost_so_far": state.cost_so_far
            })


# =================测试入口===========================
def run_demo():
    # 准备演示文件给read_file
    Path("./demo.txt").write_text("demo file:hello react agent", encoding="utf-8")

    print("====Test1:calculator ===")
    print(run_react_agent("帮我计算(12+34)*5", trace_file="./t1.jsonl"))

    print("\n=====Test2:search docs ====")
    print(run_react_agent("告诉我什么是pydantic", trace_file="./t2.jsonl"))

    print("\n ====Test3: 步数耗尽=====")
    print(run_react_agent("反复搜索react", trace_file="./t3.jsonl", max_step=1))

    print("\n ====Test4: read file ====")
    print(run_react_agent("读取 demo.txt 的内容", trace_file="./t4.jsonl"))

if __name__ == "__main__":
    run_demo()

