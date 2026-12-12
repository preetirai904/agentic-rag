# AI Agents and Multi-Agent Systems

An AI agent is a system in which a language model decides which actions to take in order to reach a goal. Unlike a single prompt and response, an agent can plan, call tools such as search engines or calculators, observe the results and decide what to do next. This loop of reasoning and acting is known as the ReAct pattern.

Multi-agent systems split a complex task between several specialised agents. Each agent has a narrow role and its own instructions, for example a planner, a researcher, a writer and a reviewer. Specialisation makes each prompt simpler, makes the system easier to debug and often improves the final quality.

Agent workflows are often modelled as graphs. Each node is an agent or a tool call, and edges decide which node runs next. Conditional edges allow loops, for example sending a draft back for revision when a reviewer rejects it. Frameworks such as LangGraph, CrewAI, AutoGen and the Claude Agent SDK provide building blocks for these graphs.

Reflection is a technique in which an agent critiques its own output before returning it. A critic agent can check facts, find missing information and request another attempt. Limiting the number of reflection rounds prevents infinite loops and keeps cost and latency under control.

The Model Context Protocol is an open standard that lets agents connect to external tools and data sources through a common interface. With MCP, a tool written once can be used by many different AI applications.

Observability is essential for agents in production. Recording a trace of every step, including the prompts, tool calls, retrieved documents and decisions, makes it possible to understand why an agent produced a particular answer and to evaluate it over time.
