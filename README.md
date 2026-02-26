<div align="center">

# InfoSeeker: A SCALABLE HIERARCHICAL PARALLEL AGENT FRAMEWORK FOR WEB INFORMATION SEEKING

[![GitHub Stars](https://img.shields.io/github/stars/nj19257/a2a_tree_framework?style=flat-square&color=yellow)](https://github.com/nj19257/a2a_tree_framework/stargazers)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.13+-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2412.xxxxx-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2412.xxxxx)

</div>


## Overview

InfoSeeker is a three-layer hierarchical system that decomposes complex queries into parallel subtasks executed by specialized agents, communicating via Model Context Protocol (MCP).

![Framework Architecture](figures/framework.png)

### Architecture

```
User Query
  └─ Host Agent (LangChain)                          # Layer 1: Orchestration
       └─ Manager Hub MCP
            ├─ SearchManager (LangChain)              # Layer 2: Task decomposition
            │    └─ Search Worker Pool MCP
            │         └─ SearchAgent x40 (Firecrawl)  # Layer 3: Parallel execution
            ├─ BrowserManager (LangChain)
            │    └─ Browser Worker Pool MCP
            │         └─ BrowserAgent x5 (Playwright)
            ├─ CodeAgent (LangChain → code_exec MCP)  # Direct connection, no pool
            └─ FilesystemAgent (LangChain → filesystem_tools MCP)
```

| Component | Type | Technology | Description |
|---|---|---|---|
| **SearchManager** | Manager + 40-worker pool | LangChain + Firecrawl MCP | Web search, information gathering |
| **BrowserManager** | Manager + 5-worker pool | LangChain + Playwright MCP | Web navigation, form filling, JS rendering |
| **CodeAgent** | Direct agent (no pool) | LangChain + code_exec MCP | Code generation and execution |
| **FilesystemAgent** | Direct agent (no pool) | LangChain + filesystem_tools MCP | File operations, directory navigation |

<!-- ### Key Features

- **Massive Parallelization**: Up to 40 concurrent search workers, 5 browser workers
- **MCP Process Isolation**: Each worker pool runs as a separate subprocess
- **Fault Tolerant**: Graceful degradation with retry logic
- **Configurable**: Pool sizes, models, and timeouts via `pool_config.yaml` -->


### Key Features

- [x] **Massive Parallelization**: Up to 40 concurrent search workers 🚀
- [x] **Hierarchical Architecture & Context Management**: Host → Managers → Workers 📂  
- [x] **MCP Integration**: Process isolation via Model Context Protocol 🔧
- [x] **Specialized Workers**: Search, Browser, Code, Filesystem 🎯
- [x] **Fault Tolerant**: Graceful degradation and retry logic 🛡️
- [ ] **Media Worker**: Chart generation and media creation 🎨
- [ ] **More Benchmarks**: Extended evaluation across diverse tasks 📊
- [ ] **Frontend**: Web-based interface for easier interaction 🖥️



## Setup

### 1. Clone and Install

```bash
git clone <https://github.com/nj19257/InfoSeeker.git>
cd InfoSeeker

conda create -n infoseeker python=3.13
conda activate infoseeker
pip install -r requirements.txt
pip install -e .
```

### 2. Build Firecrawl MCP Server

```bash
cd src/infoseeker/mcp_servers/firecrawl-mcp-server
npm install
npm run build
```

### 3. Set Environment Variables

Create a `.env` file at the project root:

```bash
OPENAI_API_KEY=your_key_here
FIRECRAWL_API_KEY=your_key_here
OPENAI_BASE_URL=https://api.openai.com/v1  # optional
```

## Quick Start

```bash
python test_run.py
```

Or use the Jupyter notebook at `examples/host_agent/host_agent_factory_test.ipynb`.

## Communication Flow

1. **User** submits query to **Host Agent**
2. **Host Agent** calls `execute_parallel()` on **Manager Hub** MCP server
3. **Manager Hub** routes to appropriate **Manager Agents** (Search, Browser, Code, Filesystem)
4. **Managers with pools** (Search, Browser) decompose tasks and call `execute_subtasks()` on their **Worker Pool** MCP servers
5. **Direct agents** (Code, Filesystem) execute tasks immediately via their own MCP connections
6. **Worker Pools** allocate workers and execute in parallel via `asyncio.gather()`
7. **Results** flow back up the hierarchy and are synthesized into the final response

## Technology Stack

- **Orchestration**: LangChain (Host Agent, all Managers, all Workers)
- **Communication**: Model Context Protocol (MCP) via FastMCP + stdio
- **Parallelization**: `asyncio.gather` within FastMCP worker pools
- **Search**: Firecrawl MCP server (web search and crawling)
- **Browser**: Playwright MCP server (`@playwright/mcp`)
- **Code Execution**: Custom `code_exec` MCP server (sandboxed terminal + file operations)
- **Filesystem**: Custom `filesystem_tools` MCP server (16 file operation tools)

## Project Structure

```
InfoSeeker/
├── src/infoseeker/
│   ├── agents/                         # Agent implementations
│   │   ├── host_agent.py              # Layer 1: Host Agent (LangChain orchestrator)
│   │   ├── search_agent.py            # Worker: Search Agent (LangChain + Firecrawl)
│   │   ├── browser_agent.py           # Worker: Browser Agent (LangChain + Playwright)
│   │   ├── code_agent.py             # Direct: Code Agent (LangChain + code_exec MCP)
│   │   └── filesystem_agent.py        # Direct: Filesystem Agent (LangChain + filesystem_tools MCP)
│   ├── managers/                       # Manager agents (task decomposition)
│   │   ├── search_manager_agent.py    # Search task decomposition + worker coordination
│   │   └── browser_manager_agent.py   # Browser task decomposition + worker coordination
│   ├── mcp_servers/                    # MCP server implementations
│   │   ├── manager_hub_parallel.py    # Manager Hub: routes to managers
│   │   ├── search_worker_pool.py      # Search Worker Pool (40 workers)
│   │   ├── browser_worker_pool.py     # Browser Worker Pool (5 workers)
│   │   ├── code_exec.py              # Code execution MCP server
│   │   ├── filesystem_tools.py        # Filesystem operations MCP server
│   │   └── firecrawl-mcp-server/      # Firecrawl MCP server (Node.js)
│   ├── backend/
│   │   └── host_agent_factory.py      # Factory: creates and wires all components
│   └── config/
│       ├── pools.py                   # Pool size loader
│       └── models.py                  # Model configuration
├── evaluate/
│   ├── evaluate_wide/                 # WideSearch benchmark (run_benchmark.py + run_evaluation.py)
│   ├── evaluate_zh/                   # BrowseComp-ZH benchmark (run_benchmark.py + run_evaluation.py)
│   └── dataset/                       # Benchmark datasets (not in repo, see evaluate READMEs)
├── examples/
│   ├── host_agent/                    # Host Agent test notebook
│   ├── managers/                      # Manager-level test notebooks
│   └── agents/                        # Agent-level test notebooks
├── pool_config.yaml                   # Worker pool size configuration
├── test_run.py                        # Quick-start test script
├── requirements.txt                   # Python dependencies
└── pyproject.toml                     # Package configuration
```

## Configuration

### Pool Sizes (`pool_config.yaml`)

```yaml
pools:
  search:
    max_pool_size: 40
  browser:
    max_pool_size: 5
```

### Models

Models are configured per-component via `ModelClientConfigs` in `host_agent_factory.py` or test notebooks. See `examples/host_agent/host_agent_factory_test.ipynb` for details.

## Benchmarks

| Benchmark | Directory | Description |
|---|---|---|
| [WideSearch](https://github.com/ByteDance-Seed/WideSearch) | `evaluate/evaluate_wide/` | Broad information seeking |
| BrowseComp-ZH | `evaluate/evaluate_zh/` | Browser-based QA (Chinese) |

![Results](figures/bar.png)

See the README in each evaluate subdirectory for usage instructions.

## References

1. Hussein Mozannar, Gagan Bansal, Cheng Tan, Adam Fourney, Victor Dibia, Jingya Chen, Jack Gerrits, Tyler Payne, Matheus Kunzler Maldaner, Madeleine Grunde-McLaughlin, et al. *Magentic-UI: Towards Human-in-the-loop Agentic Systems*. GitHub repository, Microsoft Research. https://github.com/microsoft/magentic-ui

2. Shilong Li, Xingyuan Bu, Wenjie Wang, Jiaheng Liu, Jun Dong, Haoyang He, Hao Lu, Haozhe Zhang, Chenchen Jing, Zhen Li, et al. *MM-BrowseComp: A Comprehensive Benchmark for Multimodal Browsing Agents*. arXiv preprint arXiv:2508.13186, 2025. https://arxiv.org/abs/2508.13186

3. Ryan Wong, Jiawei Wang, Junjie Zhao, Li Chen, Yan Gao, Long Zhang, Xuan Zhou, Zuo Wang, Kai Xiang, Ge Zhang, Wenhao Huang, Yang Wang, Ke Wang. *WideSearch: Benchmarking Agentic Broad Information-Seeking*. arXiv preprint arXiv:2508.07999, 2025. https://arxiv.org/abs/2508.07999

4. Firecrawl Contributors. *Firecrawl: Turn entire websites into LLM-ready markdown or structured data*. GitHub repository. https://github.com/firecrawl/firecrawl

## Citation

If you find the InfoSeeker Framework useful in your research or projects, please cite our work:

```bibtex
@article{hw2024infoseeker,
  title={InfoSeeker: A Scalable Hierarchical Parallel Agent Framework for Web Information Seeking},
  author={Ka Yiu Lee*, Yuxuan Huang*, Zhiyuan He*, Huichi Zhou*, Kun Shao, Meng Fang and Jun Wang},
  journal={arXiv preprint arXiv:2412.xxxxx},
  year={2025}
}
```
