# Research Literature Map

**Search cut-off:** 15 December 2026  
**Purpose:** Map relevant published work to the current simulator and proposed experiments. This is a curated starting set, not a systematic review.

## A. Directly related stacking and relocation research

### 1. Container relocation problem: a systematic review and bibliometric analysis (2026)
- Journal: Journal of Shipping and Trade.
- DOI: https://doi.org/10.1186/s41072-026-00231-9
- Coverage: 342 papers from 2006–2025.
- Relevance: Establishes the broader CRP research landscape and terminology. Use it to expand the search for variants, constraints, and benchmark conventions.
- Fit: High, but CRP formulations may assume a fixed retrieval sequence unlike this repository's online arrival and uncertain retrieval-time setting.

### 2. A survey of optimization methods for Block Relocation and PreMarshalling Problems (2022)
- Journal: Computers & Industrial Engineering, 172, 108529.
- DOI: https://doi.org/10.1016/j.cie.2022.108529
- Methods covered: mathematical programming, heuristics, metaheuristics, and tree search including branch-and-bound, beam search, and A*.
- Relevance: Main map for adding classical optimisation baselines before adding more neural policies.
- Fit: High for stacking structure; assumptions must be checked.

### 3. An exact algorithm for the unrestricted container relocation problem with new lower bounds and dominance rules (2023)
- Journal: European Journal of Operational Research, 304(2), 494–514.
- DOI: https://doi.org/10.1016/j.ejor.2022.04.006
- Method: iterative-deepening branch-and-bound, lower bounds, and dominance rules.
- Relevance: Motivates exact small-instance references and admissible lower bounds.
- Fit: Partial. The unrestricted CRP formulation must be mapped to the simulator before reuse.

### 4. A policy-based Monte Carlo tree search method for container pre-marshalling (2024)
- Journal: International Journal of Production Research, 62(13), 4776–4792.
- DOI: https://doi.org/10.1080/00207543.2023.2279130
- Method: policy-guided MCTS with composite reshuffling rules and heuristic rollouts; compared with Q-learning.
- Relevance: Direct support for investigating policy-guided tree search and rollout continuation policies.
- Fit: High for search design, but pre-marshalling is not the same online placement problem.

### 5. A three-stage heuristic for optimizing container relocations in maritime container terminals (2024)
- Journal: Transport, 39(2), 146–160.
- DOI: https://doi.org/10.3846/transport.2024.21668
- Method: Extends decision horizon across multiple blockers rather than choosing each blocker destination only from local indicators.
- Relevance: Supports multi-item look-ahead and stronger non-neural baselines.
- Fit: High conceptually; adapt the formulation to this simulator.

### 6. The parallel stack loading problem of minimizing the exact number of relocations (2024)
- Journal: Computers & Operations Research, 169, 106712.
- DOI: https://doi.org/10.1016/j.cor.2024.106712
- Method: integer programming and nested branch-and-bound for exact relocation minimisation.
- Relevance: Important warning about surrogate objectives. It supports exact references on small restricted instances.
- Fit: High for stack loading, subject to matching assumptions.

### 7. Regulating the imbalance for the container relocation problem: a deep reinforcement learning approach (2024)
- Journal: Computers & Industrial Engineering, article 110111.
- DOI: https://doi.org/10.1016/j.cie.2024.110111
- Method: predicts stochastic retrieval dates, then uses predictions as inputs to a DRL relocation policy.
- Relevance: Supports prediction-assisted optimisation and explicit treatment of retrieval-time uncertainty.
- Fit: High conceptually. The prediction task and data distribution differ from the synthetic scenarios in this repository.

### 8. Learning-based hybrid algorithms for container relocation problem with storage plan (2025)
- Journal: Transportation Research Part E, 197, 104048.
- DOI: https://doi.org/10.1016/j.tre.2025.104048
- Method: mixed-integer formulation, A* solutions, PPO with attention, lower-bound-based reward shaping, and ensemble learning.
- Relevance: Strong motivation for combining exact/search signals with learning rather than relying on a standalone DQN.
- Fit: Very high conceptually. Reproduce only after mapping its CRPSP assumptions to the current simulator.

## B. Warehouse operations and digital twins

### 9. Machine Learning in Warehouse Management: A Survey (2024)
- Journal: Procedia Computer Science, 232, 2790–2799.
- DOI: https://doi.org/10.1016/j.procs.2024.02.096
- Coverage: ML applications in storage location assignment, order picking, and warehouse management.
- Relevance: Helps distinguish our stack placement task from broader SLAP and order-picking problems.

### 10. Dynamic Storage Location Assignment in Warehouses Using Deep Reinforcement Learning (2022)
- Journal: Technologies, 10(6), 129.
- DOI: https://doi.org/10.3390/technologies10060129
- Method: Action-masked PPO using warehouse capacity, multi-hot product identity, re-entry status, and date features. The authors compared PPO with DQN and report better learning behavior for PPO in their case study.
- Evidence: Five training seeds and a chronological train/test split using 12 months for training and two later months for testing. The paper reports 6.3% lower transport cost than the manual ABC baseline. A DoS-Quantile heuristic achieved lower total cost than PPO in the reported test table, so PPO did not beat every benchmark.
- Relevance: Strong reason to add masked PPO as a controlled baseline before investing in GNN complexity. Also shows the value of temporal holdouts and real operational data.
- Fit: High for the storage-assignment theme, but not a direct match for the current finite-stack reshuffling objective.

### 11. Deep reinforcement learning for dynamic order picking in warehouse operations (2025)
- Journal: Computers & Operations Research, 182, 107112.
- DOI: https://doi.org/10.1016/j.cor.2025.107112
- Relevance: Dynamic order picking with an autonomous picking device. Useful for a later extension into routing and resource scheduling.
- Fit: Adjacent, not a direct benchmark for stack reshuffling.

### 12. AI-enhanced Digital Twin systems for warehouse logistics optimization: A review of challenges with solutions and future directions (2026)
- Journal: ICT Express, 12(2), 459–479.
- DOI: https://doi.org/10.1016/j.icte.2026.01.009
- Relevance: Frames the digital twin as a combination of a virtual warehouse, AI optimisation, IoT, and operational data.
- Fit: Useful for architecture and future integration. The current project is a simulation-backed digital-twin prototype, not a connected industrial digital twin.

### 13. Towards a digital twin solution for manual order-picking operations in a wholesale distribution center (2026)
- Journal: Simulation Modelling Practice and Theory, 147, 103246.
- DOI: https://doi.org/10.1016/j.simpat.2025.103246
- Relevance: Real-world warehouse process modelling and simulation-based decision support.
- Fit: Adjacent; useful for the future validation and operational-data roadmap.

## C. Additional storage, robotics, and energy literature

### 14. Reinforcement learning approach for outbound container stacking in container terminals (2025)
- Journal: Computers & Industrial Engineering, article 111069.
- DOI: https://doi.org/10.1016/j.cie.2025.111069
- Method: Monte Carlo Q-learning for assigning arriving outbound containers to stacks, with a reward designed to reduce future rehandling.
- Relevance: Directly addresses storage decisions whose consequences appear during later retrieval.
- Fit: Very high conceptually. Compare the problem assumptions and data access before transferring the method.

### 15. Data-driven reinforcement learning-based optimization of shared warehouse storage locations (2025)
- Journal: Computers & Industrial Engineering, article 111195.
- DOI: https://doi.org/10.1016/j.cie.2025.111195
- Method: Demand indicators at multiple time granularities and RL for dynamic shared-storage allocation.
- Relevance: Supports adding demand dynamics and shared-capacity constraints in a later simulator extension.
- Fit: Adjacent to the current single-warehouse stack model.

### 16. Deep Reinforcement Learning for path planning and storage policy in automated warehouses (2026)
- Journal: European Journal of Operational Research, in press.
- DOI: https://doi.org/10.1016/j.ejor.2026.08.040
- Method: GRU-attention DRL for joint AGV path planning and storage assignment, with dynamic priorities and traffic.
- Relevance: Strong future direction for a second simulator that couples storage allocation with mobile-robot routing.
- Fit: Not directly implementable in the current simulator because it has no AGVs, aisle graph, paths, or collision constraints.

### 17. A deep reinforcement learning framework for real-time joint task assignment and storage allocation problems considering random tasks in automated container terminals (2025)
- Journal: Computers & Industrial Engineering, article 111544.
- DOI: https://doi.org/10.1016/j.cie.2025.111544
- Method: Attention-based actor and critic networks for joint AGV task assignment and storage allocation under task uncertainty.
- Relevance: Supports a future multi-resource scheduling extension.
- Fit: Adjacent; requires AGV tasks, travel times, and resource constraints absent from the current model.

### 18. Multi-objective simulation-optimization for integrated automated storage and retrieval systems planning considering energy consumption (2024)
- Journal: Computers & Industrial Engineering, article 109979.
- DOI: https://doi.org/10.1016/j.cie.2024.109979
- Method: Simulation-optimization with energy and travel-time objectives.
- Relevance: Supports a later multi-objective benchmark that reports energy and travel trade-offs.
- Fit: Adjacent; the current simulator must first model movement distance, equipment, and energy before these metrics are meaningful.

## D. Multi-agent planning and graph-based optimisation

### 19. Lifelong Multi-Agent Path Finding in Large-Scale Warehouses (AAAI 2021)
- DOI: https://doi.org/10.1609/AAAI.V35I13.17344
- Method: Rolling-Horizon Collision Resolution for continual multi-agent path finding; evaluated at large warehouse scales.
- Relevance: Foundation for a later robot-navigation extension.
- Fit: Not applicable to the current stack-placement action space. Do not add MAPF until robot positions, paths, aisle geometry, and collision constraints exist in the simulator.

### 20. Reversible Action Design for Combinatorial Optimization with Reinforcement Learning (2021)
- Authors: Fan Yao, Renqin Cai, Hongning Wang.
- Paper: https://arxiv.org/abs/2102.07210
- Method: GNN representations and deep Q-learning over reversible perturbations of graph solutions.
- Relevance: Useful background for graph-based combinatorial optimisation and non-greedy action design.
- Fit: Methodological inspiration, not a direct warehouse solution.

## E. Autonomous research agents and verification

### 21. Autonomous Research Agents: A Survey of AI Scientists and the Verification Gap (2026)
- Paper: https://arxiv.org/abs/2608.05179
- Relevance: Highlights the gap between generated research claims and reproducible evidence. Supports independent verification, traceable artifacts, and human approval gates in our research lab.
- Status: Preprint; treat as a survey contribution, not a peer-reviewed result unless its publication status changes.

### 22. Large Language Model Agents for Autonomous Scientific Research: A Lifecycle Survey of Methods, Systems, Benchmarks, and Risks (2026)
- Journal: Journal of Superintelligence, 1(2), 8.
- DOI: https://doi.org/10.3390/superintelligence1020008
- Relevance: Covers literature review, hypothesis generation, experiment design and execution, reporting, benchmarks, and reliability risks.
- Status: Published survey. Use its verification and provenance themes when building our research agents.

## F. Graph learning and reinforcement learning for combinatorial optimisation

### 23. Graph Learning for Combinatorial Optimization: A Survey of State-of-the-Art (2021)
- Journal: Data Science and Engineering, 6, 119–141.
- DOI: https://doi.org/10.1007/s41019-021-00155-3
- Coverage: Graph learning methods for combinatorial optimisation, including one-shot prediction and autoregressive construction with search heuristics.
- Relevance: Helps choose between direct graph policies and graph-guided search.
- Fit: Methodological foundation; not warehouse-specific.

### 24. Reinforcement Learning for Combinatorial Optimization: A Survey (2021)
- Journal: Computers & Operations Research, 134, 105400.
- DOI: https://doi.org/10.1016/j.cor.2021.105400
- Coverage: Policy-based and value-based RL, graph representations, and comparisons with classical heuristics.
- Relevance: Explains why fair benchmark design is difficult when studies use different problem instances and assumptions.
- Fit: High for methodology and experimental design.

### 25. Learning to Branch in Combinatorial Optimization With Graph Pointer Networks (2024)
- Journal: IEEE/CAA Journal of Automatica Sinica, 11(1), 157–169.
- DOI: https://doi.org/10.1109/JAS.2023.124113
- Method: Graph neural network encodes graph features; a pointer mechanism combines global and historical features to select branch variables.
- Relevance: Supports a future graph-based action-ranking or learned branch-selection policy, especially after we build an exact search solver.
- Fit: Methodological, not a direct warehouse policy.

### 26. Exact Combinatorial Optimization with Graph Convolutional Neural Networks (NeurIPS 2019)
- Conference paper: Advances in Neural Information Processing Systems 32.
- Paper: https://proceedings.neurips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html
- Method: Learns variable-selection policies for branch-and-bound from the variable-constraint bipartite graph of a MILP.
- Relevance: A strong precedent for using GNNs to accelerate exact optimisation rather than replacing the solver.
- Fit: Future exact-solver extension.

## G. How to use this literature

For each paper, the literature registry should eventually record:

- Exact problem definition.
- State, action, transition, and objective.
- Deterministic or stochastic assumptions.
- Retrieval-order assumptions.
- Capacity and compatibility constraints.
- Information available to the policy.
- Algorithm and baseline set.
- Instance sizes and benchmark source.
- Metrics and statistical protocol.
- Code/data availability.
- Peer-review and publication status.
- Which repository experiment it motivates.

Do not copy a reported percentage or ranking into our project results. Paper results and our reproduced results must remain separate.

## H. Highest-value reading order

1. Lersteau & Shen (2022): method taxonomy.
2. Tanaka et al. (2024): exact relocation objective and small-instance references.
3. Wang et al. (2024): policy-guided MCTS.
4. Lee & Cho (2025): outbound stacking and future rehandling.
5. Wang et al. (2025): A* + PPO hybrid.
6. Tang et al. (2024): prediction-assisted DRL.
7. Zhou et al. (2026): broad CRP review.
8. The 2022 dynamic storage assignment study: evidence from a real warehouse.
9. The graph-learning and RL-for-combinatorial-optimisation surveys: representation and fair comparisons.
10. Learning to Branch and Exact Combinatorial Optimization with GCNs: future learned search guidance.
11. The two 2026 autonomous-research surveys: verification and provenance.
12. Warehouse digital-twin and energy optimisation papers: future system architecture.
13. Joint AGV/storage papers and Lifelong MAPF: only when the simulator gains mobile robots and paths.
