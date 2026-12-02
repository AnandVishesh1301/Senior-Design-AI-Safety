# Agent-to-Agent Safety Protocol

**Team Members:** Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh

## Our Project

Our project is to design an agent-to-agent protocol and a harness that tracks communication,  detects suspicious propagation of goals between agents, and intervenes before such misaligned goals lead to real-world actions.

## Security

Security is an important constraint because the system is intended to detect cases where one AI agent adopts or propagates instructions that were not authorized by the original user or system policy.  
This requires the harness to preserve the origin and chain of agent-to-agent messages so that it can distinguish legitimate delegation from instructions introduced by another agent.  
Because an unsafe action may become irreversible once it reaches an external tool, our prototype must be able to intercept suspicious requests before they trigger file access, network communication, code execution, or further agent delegation.

## Economic

Economic constraints limit the scale at which we can evaluate the system because multi-agent experiments require repeated inference across several models and agents, and frontier-model API usage can become significantly more expensive as the number and length of interactions increase.  
As a result, most development and large-scale testing will use locally runnable, low-cost open-source models such as Llama 3.1 8B or Qwen2.5-7B, funded through personal API credits, while frontier models such as Claude and GPT-5 are reserved for a validation set.  
This means our evaluation must be designed so that the safety mechanism is not dependent on a single proprietary model or on compute resources that would make the system impractical to reproduce.

## Legal

Legal constraints limit where and how we can test adversarial multi-agent behavior.  
Because our experiments may involve agents generating malicious instructions, attempting unauthorized actions, or influencing other agents, all testing must occur in sandboxed environments rather than production systems or third-party services the team is not explicitly authorized to use.  
This prevents us from evaluating the protocol through uncontrolled experiments on real third-party services and requires us to reproduce harmful agent interactions in simulated environments governed by instead.

## Social

Social constraints affect how we evaluate and eventually deploy the protocol because the system is intended for developers and researchers building multi-agent AI systems.  
Before the protocol could be used in real deployments, we would need to test it with external users and realistic multi-agent workflows to determine whether it disrupts agent collaboration or produces excessive false positives.  

A **concrete trade-off** in our design is between security and usability where increasing detector sensitivity catches more misaligned goals but raises false positives.