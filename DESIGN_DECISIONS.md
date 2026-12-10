# Jupyter-Notebook-MCP — Design Decisions

## Project philosophy

Jupyter-Notebook-MCP is designed for coding agents working with notebooks. The aim is to give agents predictable, useful tools while keeping context consumption reasonable and preserving the natural notebook workflow.

The decisions below describe the reasoning behind the current design. They are trade-offs rather than strict rules, and can be revisited when a concrete use case or implementation problem makes an alternative worthwhile.

## Cell identity and concurrency

### Source-based content hashes

The content hash represents the source code the agent has seen. It answers whether that source has changed, rather than whether every aspect of the cell is unchanged. Outputs, metadata and execution counts can change independently without invalidating the agent's understanding of the code. Cell identity and source version are separate concepts, so identical sources having identical hashes is acceptable.

In Code Mode, a workflow can forward a bare hash directly from a read to an edit or execution and show the agent only the final result. `read_cell` and `read_cells` return `content_hash_hint` to prompt the agent to review the cell source and then pass the exact hash as a literal argument. A workflow that automatically forwards the hash now has to extract it from the hint. That extra step makes it harder to skip source review by accident during ordinary tool chaining. The server checks that the hash matches the current source.

`edit_cell` and `add_cell` return the hash directly. The agent is allowed to chain it because it already knows the source it supplied.

### Notebook save conflicts

The existing locking, validation and save checks are intended to make conflicts uncommon in normal use. Notebook execution can have side effects that cannot generally be rolled back, so transactional execution would introduce complexity without providing a complete solution. Additional safeguards are worth considering if a realistic failure case is found that the existing checks do not cover.

## Notebook interaction and context management

### Per-cell output budgets

When an agent chooses to execute or read multiple cells, it knows how many cells it is requesting and the output allowance for each one. The potential output size is therefore predictable from its own request. A per-cell budget also gives each cell a fair opportunity to communicate its result, independently of how much output other cells produce. A shared batch budget could make the information returned for one cell depend on unrelated cells in the same request.

Previews preserve original output indices so an agent can retrieve richer text, images, or audio explicitly without expanding every preview. Read, mutation and execution results use separate shapes so edits and execution avoid echoing full source the agent already has.

### Notebook navigation

The overview and search tools provide complementary ways to discover notebook content: headings convey the author's structure, while search locates specific code or text. A short preview of each cell would not necessarily convey its purpose; imports, comments or setup statements can occupy the first few lines without describing what the cell actually does. Such previews would consume context without reliably improving the agent's understanding.

### Whole-cell source reads

Cells are the natural unit of work in a notebook. The intended workflow encourages small, focused cells that can be understood individually. Line-based reading is useful for large source files, but supporting it here would add another layer of navigation for a problem that is better addressed by organizing notebook code into manageable cells.

### Whole-cell source replacement

For small, focused cells, supplying the complete replacement source is a straightforward and predictable editing operation. It also allows the agent to reason about the resulting cell as a whole. Patch-based and exact-text replacement tools would primarily benefit large cells, which are not the preferred structure for this project.

## Kernel lifecycle and execution

### Implicit kernel startup

Execution is what requires a kernel, so starting one is naturally part of executing a cell. A separate startup tool would add a lifecycle step the agent normally does not need to manage. The read-only `kernel_status` tool lets the agent inspect existing runtime state without changing that workflow.

### Fresh kernel notification

The agent needs to know whether the execution it just performed used a fresh kernel, since variables, imports and other runtime state from previous calls may no longer exist. Checking kernel status beforehand cannot fully replace this information: the kernel's state may change between inspection and execution. Reporting freshness as part of execution communicates what actually happened.

### Interrupt semantics

The tool returns `interrupted: true` when the running cell reports `KeyboardInterrupt` and the kernel reaches idle within five seconds of the request. Every `interrupted: false` response includes a `hint` explaining why the tool could not send or confirm the interrupt. A cell that catches the interrupt can keep running or exit without reporting `KeyboardInterrupt`.

Jupyter sends the interrupt using the kernelspec's `interrupt_mode`. If the cell finishes and the kernel reaches idle without a `KeyboardInterrupt` reply, the tool returns `interrupted: false` with a hint that the cause is unknown. The Jupyter protocol leaves the exception name to the kernel, and an idle message can also follow natural completion.

Execution timeout recovery uses the timed-out cell's idle message to decide whether to keep the kernel.

### Per-cell execution timeout

Each cell is an independent execution unit and receives its own timeout. An agent requesting a batch of cells can therefore anticipate the timeout allowance for each cell, rather than having later cells inherit whatever time remains from earlier ones. The timeout error includes a bounded preview for immediate diagnosis. The notebook save preserves collected outputs for follow-up reads.

### Widget support

The current focus is on code execution, notebook editing and useful outputs for agents. Interactive widget state and frontend-specific behavior are not part of that workflow at present. Supporting them would expand the project into areas that are more naturally handled by a notebook frontend.

### Environment discovery

The project focuses on working with notebooks and their kernels rather than providing general-purpose Python environment management. Additional interpreter discovery tools and environment details in notebook overviews are not currently needed for the intended coding-agent workflow.

## Persistence and performance

### Notebook loading and saving

Loading notebooks from disk and saving them through atomic replacement keeps the persistence model relatively simple and avoids maintaining a second cached representation that must stay synchronized with external editors. Incremental persistence, whole-notebook caching, dirty tracking and changes to legacy cell-ID generation are not current priorities. Their value depends on whether the existing approach presents a meaningful problem in actual use.

### Search process isolation

Running regex searches in an isolated subprocess makes it possible to terminate a problematic search without compromising the server's responsiveness. Starting a process for each search has a cost, particularly on Windows, but isolation is currently more valuable than speculative latency improvements. A different approach would make sense if measurements showed that startup overhead materially affects the agent's workflow.

Search pagination caches continuation points tied to the saved notebook revision. This lets a later page resume without matching earlier lines again or keeping a full notebook snapshot in memory.

## Security and deployment

### Trusted local execution

The intended deployment is a trusted local MCP server used by a coding agent. Executing arbitrary Python and accessing files with the user's permissions are core capabilities of that workflow, rather than accidental privileges. Sandboxing, filesystem confinement and multi-tenant authorization would address a different deployment model. If the server is exposed to untrusted or remote users, those trade-offs would need to be reconsidered.

Protocol integrity and reliable execution still matter in a trusted environment. In particular, kernel output must not interfere with MCP stdio communication.

## Accepted improvement directions

The design is still evolving. The following improvements are consistent with its current goals:

- Consider MIME-aware output search as a lower-priority improvement.
- Measure actual MCP response duplication and investigate search startup costs if they become meaningful problems.

## Reviewing the project

The most useful reviews focus on correctness, notebook integrity, kernel lifecycle, agent error recovery and the actual information an agent needs to perform its next action. Context efficiency includes both the size of tool definitions and the usefulness of tool responses, not simply minimizing every response regardless of its purpose.

Alternative designs are welcome when they address a concrete problem or improve an important workflow. Understanding the existing rationale helps distinguish such improvements from differences in design preference. Reviewing a consistent source revision, separating confirmed issues from hypotheses, and summarizing resolved findings briefly also makes repeated reviews more useful.
