"""Pydantic API schemas — WebSocket contracts and MCP tool input schemas (Blueprint §3.3, §4.3.1).

Scope (Pydantic boundary rule):
    ✓  API request/response contracts (WsMessage, WsResponse)
    ✓  MCP tool input schemas (Arc, Commodity, SolveMcnfInput)
    ✗  Solver hot-paths (plain dicts passed to OR-Tools)
    ✗  Data-pipeline internals
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# WebSocket message schemas
# ---------------------------------------------------------------------------


class WsMessage(BaseModel):
    """Incoming WebSocket message from the frontend."""

    role: str = Field(default="user", description="Sender role: 'user' | 'assistant'")
    content: str = Field(..., min_length=1, description="Message text content")
    request_id: str | None = Field(
        default=None,
        max_length=64,
        description="Client-generated id, echoed on the reply and used to stop this request",
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Client-generated id of the visible conversation (MLflow session id)",
    )


class WsResponse(BaseModel):
    """Outgoing WebSocket message to the frontend."""

    role: str = Field(default="assistant")
    content: str
    tool_used: str | None = None
    solver_result: dict | None = None
    intent: str | None = None  # populated by Stage 4 orchestrator
    intent_confidence: float | None = None
    rag_documents: list[dict] | None = None  # populated by Stage 4 CRAG agent
    human_approval_required: bool = False  # True → frontend shows approval dialog
    decision_id: str | None = None  # UUID for the pending HiTL approval stored in Redis
    kg_subgraph: dict | None = None  # nodes/edges for vis-network graph panel
    error: str | None = None  # error message if orchestrator raised an exception
    # Diagnostic: numeric grounding check of the synthesized answer (P2).
    answer_check: dict | None = None
    # MLflow trace of this request; the client posts feedback against it.
    trace_id: str | None = None


# ---------------------------------------------------------------------------
# MCNF tool input schemas (Blueprint §4.3.1)
# Used by the LangChain StructuredTool and server_ortools MCP server.
# ---------------------------------------------------------------------------


class Arc(BaseModel):
    """Network arc.

    ``from_node`` uses alias ``"from"`` so JSON from the LLM uses the
    canonical field name while Python avoids the reserved keyword.
    """

    model_config = ConfigDict(populate_by_name=True)

    from_node: str = Field(..., alias="from", description="Source node ID")
    to: str = Field(..., description="Destination node ID")
    capacity: float = Field(..., gt=0, description="Arc capacity (units)")
    cost_per_unit: float = Field(..., ge=0, description="Cost per unit of flow")


class Commodity(BaseModel):
    """A source-sink demand pair for MCNF."""

    source: str = Field(..., description="Source node ID")
    sink: str = Field(..., description="Sink node ID")
    demand: float = Field(..., gt=0, description="Units to route from source to sink")


class SolveMcnfInput(BaseModel):
    """Input validation schema for the solve_mcnf tool (Blueprint §4.3.1).

    Constraints:
        * nodes  — at least 2 distinct node IDs
        * arcs   — at least 1 directed arc
        * commodities — at least 1 source/sink demand pair
    """

    nodes: list[str] = Field(..., min_length=2, description="All node IDs in the network")
    arcs: list[Arc] = Field(
        ..., min_length=1, description="Network arcs with capacity and unit cost"
    )
    commodities: list[Commodity] = Field(
        ..., min_length=1, description="Commodities to route (source, sink, demand)"
    )

    @model_validator(mode="after")
    def _check_references(self) -> SolveMcnfInput:
        known = set(self.nodes)
        for a in self.arcs:
            if a.from_node not in known or a.to not in known:
                raise ValueError(
                    f"arc {a.from_node}->{a.to} references an unknown node (nodes: {sorted(known)})"
                )
        for c in self.commodities:
            if c.source not in known or c.sink not in known:
                raise ValueError(f"commodity {c.source}->{c.sink} references an unknown node")
            if c.source == c.sink:
                raise ValueError(f"commodity source and sink must differ (both {c.source})")
        return self


# ---------------------------------------------------------------------------
# Solver input schemas — one per intent, used with structured LLM extraction
# (mirrors SolveMcnfInput; Blueprint §4.3.1 / §5.1.2 parameter-extraction gate)
# ---------------------------------------------------------------------------


class JspOperation(BaseModel):
    """One operation of a job: runs on ``machine`` for ``duration`` time units."""

    machine: int = Field(..., ge=0, description="Machine ID the operation runs on")
    duration: int = Field(..., gt=0, description="Processing time in periods")


class JspJob(BaseModel):
    operations: list[JspOperation] = Field(
        ..., min_length=1, description="Ordered operations of this job (precedence chain)"
    )


class SolveJspInput(BaseModel):
    """Input schema for the solve_jsp tool (job-shop scheduling)."""

    jobs: list[JspJob] = Field(..., min_length=1, description="Jobs to schedule")


class VrpLocation(BaseModel):
    id: str = Field(..., description="Location identifier")
    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")
    demand: int = Field(..., ge=0, description="Units demanded (0 for the depot)")


class SolveVrpInput(BaseModel):
    """Input schema for the solve_vrp tool (capacitated vehicle routing)."""

    depot: int = Field(default=0, ge=0, description="Index of the depot in locations")
    locations: list[VrpLocation] = Field(
        ..., min_length=1, description="All stops including the depot"
    )
    vehicle_capacity: int = Field(..., gt=0, description="Max load per vehicle")
    num_vehicles: int = Field(..., ge=1, description="Fleet size")

    @model_validator(mode="after")
    def _check_depot_and_ids(self) -> SolveVrpInput:
        if self.depot >= len(self.locations):
            raise ValueError(
                f"depot index {self.depot} is out of range for {len(self.locations)} locations"
            )
        if self.locations[self.depot].demand != 0:
            raise ValueError("the depot must have demand 0")
        ids = [loc.id for loc in self.locations]
        if len(set(ids)) != len(ids):
            raise ValueError("location ids must be unique")
        return self


class RobustSupplier(BaseModel):
    cost_mean: float = Field(..., ge=0, description="Nominal unit cost")
    cost_uncertainty: float = Field(..., ge=0, description="Unit-cost uncertainty half-width")
    capacity: float = Field(..., gt=0, description="Maximum units this supplier can provide")


class SolveRobustInput(BaseModel):
    """Input schema for the solve_robust_minmax tool (robust allocation)."""

    suppliers: list[RobustSupplier] = Field(..., min_length=1)
    demand: float = Field(..., gt=0, description="Total demand to fulfil")
    omega: float = Field(default=1.0, ge=0, description="Robustness / uncertainty budget")


class MeioStage(BaseModel):
    holding_cost: float = Field(..., ge=0, description="Per-unit holding cost at this stage")
    demand_std: float = Field(..., ge=0, description="Demand standard deviation")
    lead_time: float = Field(..., ge=0, description="Processing lead time (periods)")
    predecessors: list[int] = Field(
        default_factory=list, description="Indices of upstream stages feeding this one"
    )


class SolveMeioInput(BaseModel):
    """Input schema for the solve_meio_gsm tool (multi-echelon inventory)."""

    stages: list[MeioStage] = Field(..., min_length=1)
    service_level: float = Field(
        default=0.95, ge=0.5, lt=1, description="Target service level (0.5 up to, not including, 1)"
    )

    @model_validator(mode="after")
    def _check_predecessors_form_a_dag(self) -> SolveMeioInput:
        n = len(self.stages)
        for i, stage in enumerate(self.stages):
            for p in stage.predecessors:
                if p == i:
                    raise ValueError(f"stage {i} lists itself as a predecessor")
                if not 0 <= p < n:
                    raise ValueError(f"stage {i} predecessor {p} is out of range (0..{n - 1})")
        state = [0] * n  # 0 unvisited, 1 on stack, 2 done

        def visit(i: int) -> None:
            state[i] = 1
            for p in self.stages[i].predecessors:
                if state[p] == 1:
                    raise ValueError(f"stage predecessors contain a cycle through stage {p}")
                if state[p] == 0:
                    visit(p)
            state[i] = 2

        for i in range(n):
            if state[i] == 0:
                visit(i)
        return self


class AnalyzeBullwhipInput(BaseModel):
    """Input schema for the analyze_bullwhip tool (demand amplification)."""

    demand_series: list[float] = Field(
        ..., min_length=3, description="Time-ordered end-customer demand observations"
    )
    lead_time: int = Field(default=1, ge=1, description="Replenishment lead time (periods)")
    forecast_window: int = Field(default=4, ge=1, description="Moving-average window (periods)")
    num_echelons: int = Field(default=2, ge=1, description="Number of supply-chain echelons")


class DisruptionSupplier(BaseModel):
    id: str = Field(..., description="Alternative supplier identifier")
    component: str = Field(..., description="Component this supplier can provide")
    cost: float = Field(..., ge=0, description="Per-unit cost from this supplier")
    capacity: float = Field(..., gt=0, description="Maximum units available")


class DisruptionDemand(BaseModel):
    component: str = Field(..., description="Affected component identifier")
    quantity: float = Field(..., gt=0, description="Units required")


class SolveDisruptionInput(BaseModel):
    """Input schema for the solve_disruption tool (re-allocation after disruption)."""

    affected_components: list[str] = Field(..., min_length=1)
    alt_suppliers: list[DisruptionSupplier] = Field(..., min_length=1)
    demands: list[DisruptionDemand] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_demands_are_affected(self) -> SolveDisruptionInput:
        affected = set(self.affected_components)
        stray = sorted({d.component for d in self.demands} - affected)
        if stray:
            raise ValueError(
                f"demand for {stray} is not for an affected component {sorted(affected)}"
            )
        return self


# ---------------------------------------------------------------------------
# Stage 4: Structured LLM output schemas (Blueprint §4.2, §4.5)
# ---------------------------------------------------------------------------

#: All valid intent labels (Blueprint §4.2 Table)
VALID_INTENTS: frozenset[str] = frozenset(
    {
        "kg_query",
        "mcnf_solve",
        "disruption_resource",
        "meio_optimize",
        "bullwhip_analyze",
        "jsp_schedule",
        "vrp_route",
        "robust_allocate",
        "contract_query",
        "multi_step",
        # Questions about the assistant itself (what it can do, example
        # questions), greetings, and requests unrelated to supply chain / ERP.
        "out_of_scope_or_help",
    }
)


class IntentClassification(BaseModel):
    """Structured output for intent classification (Blueprint §4.2).

    Used with ``llm.with_structured_output(IntentClassification)``.
    """

    intent: str = Field(
        ...,
        description=(
            "One of: kg_query, mcnf_solve, disruption_resource, meio_optimize, "
            "bullwhip_analyze, jsp_schedule, vrp_route, robust_allocate, "
            "contract_query, multi_step, out_of_scope_or_help"
        ),
    )
    intent_confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0.0–1.0")
    ddd_context: str = Field(
        ...,
        description="DDD bounded context: 'visibility' | 'inventory' | 'compliance'",
    )
    reasoning: str = Field(..., description="One-sentence reasoning for the classification")


class EntityExtractionResult(BaseModel):
    """Structured output for KG entity extraction (Blueprint §4.5)."""

    entities: list[str] = Field(
        ..., description="Supply-chain entity names extracted from the query"
    )
    entity_types: list[str] = Field(
        ...,
        description=(
            "Entity type for each entity: "
            "'Supplier' | 'Component' | 'Product' | 'DistributionCenter'"
        ),
    )


class RelationSelectionResult(BaseModel):
    """Structured output for KG traversal relation path selection (Blueprint §4.5)."""

    relation_path: list[str] = Field(
        ...,
        description=(
            "Ordered list of Neo4j relationship types to traverse. "
            "Valid types: PROVIDES, USED_IN, PROCESSED_AT, SHIPS_TO, BOUND_BY, SUPPLIED_BY"
        ),
    )
    reasoning: str = Field(..., description="One-sentence reasoning for the chosen traversal path")
