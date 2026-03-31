import os
import datetime
import pandas as pd
from typing import TypedDict, List, Literal, Annotated
import operator

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, END


# ─── Load Orders from Excel ───────────────────────────────────
def load_orders_from_excel(filepath: str) -> dict:
    df = pd.read_excel(filepath)
    orders = {}

    for order_id, group in df.groupby("order_id"):
        order_id_str = str(order_id)
        first_row = group.iloc[0]

        items = []
        for _, row in group.iterrows():
            items.append({
                "name": str(row["item_name"]),
                "category": str(row["category"]).lower(),
                "price": float(row["price"])
            })

        orders[order_id_str] = {
            "order_id": order_id_str,
            "customer_name": str(first_row["customer_name"]),
            "date_purchased": str(first_row["date_purchased"])[:10],
            "items": items,
            "total": float(first_row["total"]),
            "payment_method": str(first_row["payment_method"]),
            "status": str(first_row["status"])
        }

    return orders


# ─── Load Stock from Excel ────────────────────────────────────
def load_stock_from_excel(filepath: str) -> list:
    df = pd.read_excel(filepath)

    df["item_name"] = df["item_name"].astype(str).str.strip()
    df["category"]  = df["category"].astype(str).str.strip().str.lower()
    df["branch"]    = df["branch"].astype(str).str.strip().str.lower()
    df["in_stock"]  = df["in_stock"].astype(str).str.strip().str.lower()
    df["quantity"]  = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["price"]     = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)

    return df.to_dict(orient="records")


# ─── Load Files ───────────────────────────────────────────────
ORDERS_FILE = "orders.xlsx"
STOCK_FILE  = "stock.xlsx"

if not os.path.exists(ORDERS_FILE):
    print(f"ERROR: '{ORDERS_FILE}' not found in {os.getcwd()}")
    exit()

if not os.path.exists(STOCK_FILE):
    print(f"ERROR: '{STOCK_FILE}' not found in {os.getcwd()}")
    exit()

ORDERS = load_orders_from_excel(ORDERS_FILE)
STOCK  = load_stock_from_excel(STOCK_FILE)

print(f"Loaded {len(ORDERS)} orders from {ORDERS_FILE}")
print(f"Loaded {len(STOCK)} stock records from {STOCK_FILE}")


# ─── Structured Output Models ─────────────────────────────────
class ReturnDecision(BaseModel):
    decision: Literal["eligible", "not_eligible", "needs_more_info"] = Field(
        description="The return eligibility decision"
    )
    order_id: str = Field(
        description="The order ID. Use 'unknown' if not provided."
    )
    customer_name: str = Field(
        description="The customer name. Use 'unknown' if not found."
    )
    reason: str = Field(
        description="Clear explanation of the decision"
    )
    next_step: Literal["refund", "exchange", "store_credit", "escalate", "provide_order_id"] = Field(
        description="Recommended next step"
    )
    message_to_customer: str = Field(
        description="Friendly response to show the customer. Max 3 sentences."
    )


# ─── State ────────────────────────────────────────────────────
# This is the shared notebook that travels through the entire workflow
class AgentState(TypedDict):
    # Conversation history — all messages
    messages: Annotated[List[BaseMessage], operator.add]

    # What the customer originally asked
    customer_input: str

    # Which type of query is this
    route: str

    # Order data if looked up
    order_data: str

    # The structured return decision
    return_decision: dict

    # The final reply to show the customer
    reply: str

    # Is this conversation finished
    is_complete: bool

    # How many times we've asked for order number
    order_attempts: int


# ─── LLM Setup ────────────────────────────────────────────────
llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=1500
)

returns_llm = llm.with_structured_output(ReturnDecision)

router_llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=10
)

# ─── Tools ────────────────────────────────────────────────────
@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its order ID."""
    order = ORDERS.get(str(order_id))

    if not order:
        return f"No order found with ID {order_id}."

    purchase_date = datetime.datetime.strptime(order["date_purchased"], "%Y-%m-%d")
    days_since    = (datetime.datetime.now() - purchase_date).days

    item_lines = []
    for item in order["items"]:
        category = item["category"]

        if category == "electronics":
            eligible = days_since <= 7
            policy   = "7-day electronics return policy"
        elif category == "grocery":
            eligible = False
            policy   = "groceries cannot be returned"
        else:
            eligible = days_since <= 30
            policy   = "30-day return policy"

        status = "ELIGIBLE" if eligible else "NOT eligible"
        item_lines.append(f"  - {item['name']} (${item['price']:.2f}): {status} [{policy}]")

    return f"""
Order ID: {order['order_id']}
Customer: {order['customer_name']}
Purchase Date: {order['date_purchased']} ({days_since} days ago)
Payment: {order['payment_method']}
Total: ${order['total']:.2f}
Items:
{chr(10).join(item_lines)}
"""


@tool
def check_store_stock(item_name: str, branch: str) -> str:
    """Check if an item is in stock at a specific branch."""
    item_lower   = item_name.strip().lower()
    branch_lower = branch.strip().lower()

    valid_branches = ["downtown", "westside", "northgate"]
    if branch_lower not in valid_branches:
        return f"Branch '{branch}' not found. Available: Downtown, Westside, Northgate."

    matches = [
        r for r in STOCK
        if r["branch"] == branch_lower
        and (item_lower in r["item_name"].lower() or r["item_name"].lower() in item_lower)
    ]

    if not matches:
        others = [
            r for r in STOCK
            if item_lower in r["item_name"].lower()
            and r["in_stock"] in ["yes", "true", "1"]
            and r["quantity"] > 0
        ]
        if others:
            branches = list(set([r["branch"].title() for r in others]))
            return f"'{item_name}' not at {branch.title()}. Available at: {', '.join(branches)}."
        return f"'{item_name}' not available at any branch."

    lines = []
    for r in matches:
        if r["in_stock"] in ["yes", "true", "1"] and r["quantity"] > 0:
            lines.append(f"  - {r['item_name']} | ${r['price']:.2f} | Qty: {r['quantity']} | In Stock")
        else:
            lines.append(f"  - {r['item_name']} | ${r['price']:.2f} | Out of Stock")

    return f"Stock at {branch.title()} for '{item_name}':\n" + "\n".join(lines)


@tool
def list_available_items(branch: str) -> str:
    """List all available items at a specific branch."""
    branch_lower = branch.strip().lower()

    valid_branches = ["downtown", "westside", "northgate"]
    if branch_lower not in valid_branches:
        return f"Branch '{branch}' not found. Available: Downtown, Westside, Northgate."

    available = [
        r for r in STOCK
        if r["branch"] == branch_lower
        and r["in_stock"] in ["yes", "true", "1"]
        and r["quantity"] > 0
    ]

    if not available:
        return f"No items in stock at {branch.title()}."

    by_cat = {}
    for r in available:
        cat = r["category"].title()
        if cat not in by_cat:
            by_cat[cat] = []
        by_cat[cat].append(f"{r['item_name']} (${r['price']:.2f}, qty: {r['quantity']})")

    lines = [f"Available at {branch.title()}:\n"]
    for cat, items in by_cat.items():
        lines.append(f"{cat}:")
        for item in items:
            lines.append(f"  - {item}")

    return "\n".join(lines)


llm_with_tools = llm.bind_tools([lookup_order, check_store_stock, list_available_items])


# ─── Shared Context ───────────────────────────────────────────
SHARED_CONTEXT = """
R Square Mart — 3 branches: Downtown, Westside, Northgate
Open 7 days, 9am–10pm | Hotline: 1800-RSQUARE

Return Policy: 30 days (electronics: 7 days, groceries: no returns)
Refunds: 3–5 business days. Items must be unused in original packaging.
Exchange: Same rules. Higher price → pay difference. Lower price → store credit.
Store Credit: Never expires, any branch, no cash conversion.
"""


# ════════════════════════════════════════════════════════════════
# LANGGRAPH NODES
# Each function below is one node in the graph
# Every node receives state, does its job, returns updated state
# ════════════════════════════════════════════════════════════════

# ─── Node 1: Router ───────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """Detects what type of query the customer has."""

    print("  [Node: router]")

    # If we already have a route in progress, keep it
    # This handles follow-up messages like "my order is 1008"
    existing_route = state.get("route", "")
    if existing_route in ["returns", "stock"]:
        # Check if previous conversation was about returns or stock
        # and this message looks like a continuation
        continuation_prompt = ChatPromptTemplate.from_messages([
            ("system", """
Is this message a continuation of the previous conversation,
or is it a completely new topic?

Reply with ONE word only: continuation or new
"""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])

        chain  = continuation_prompt | router_llm
        result = chain.invoke({
            "input":   state["customer_input"],
            "history": state["messages"]
        })
        is_continuation = result.content.strip().lower()

        if is_continuation == "continuation":
            print(f"  [Continuing route: {existing_route}]")
            return {**state, "route": existing_route}

    # Fresh classification
    prompt = ChatPromptTemplate.from_messages([
        ("system", """
Classify the customer message into one category.
Consider the conversation history if provided.

- returns  → return or exchange request, or providing order number for a return
- stock    → product availability question
- general  → store info, timings, policies, complaints

Reply with ONE word only: returns, stock, or general
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    chain  = prompt | router_llm
    result = chain.invoke({
        "input":   state["customer_input"],
        "history": state["messages"]
    })
    route = result.content.strip().lower()

    if route not in ["returns", "stock", "general"]:
        route = "general"

    print(f"  [Routed to: {route}]")
    return {**state, "route": route}

# ─── Node 2: Get Order Number ─────────────────────────────────
def get_order_number_node(state: AgentState) -> AgentState:
    """Asks the customer for their order number if not provided."""

    print("  [Node: get_order_number]")

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""
You are a returns specialist for R Square Mart.
{SHARED_CONTEXT}
The customer wants to make a return or exchange.
Politely ask them for their order number if they haven't provided it.
If they already mentioned an order number, acknowledge it.
Max 2 sentences.
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    response = llm.invoke(
        prompt.invoke({
            "input": state["customer_input"],
            "history": state["messages"]
        }).to_messages()
    )

    reply = response.content

    return {
        **state,
        "reply": reply,
        "messages": state["messages"] + [
            HumanMessage(content=state["customer_input"]),
            AIMessage(content=reply)
        ],
        "order_attempts": state.get("order_attempts", 0) + 1
    }

# ─── Node 3: Lookup Order ─────────────────────────────────────

def lookup_order_node(state: AgentState) -> AgentState:
    """Extracts the order number from the message and looks it up."""

    print("  [Node: lookup_order]")

    # Ask Claude to extract the order number
    extract_prompt = ChatPromptTemplate.from_messages([
        ("system", """
Extract the order number from the customer message.
Also check the conversation history for any order number mentioned.
Reply with ONLY the order number digits, nothing else.
If no order number found anywhere, reply with: none
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    extract_chain = extract_prompt | router_llm
    extracted     = extract_chain.invoke({
        "input":   state["customer_input"],
        "history": state["messages"]
    })
    order_id = extracted.content.strip()

    # No order ID found
    if order_id.lower() == "none" or not order_id:
        return {
            **state,
            "order_data": "no_order_id",
            "messages": state["messages"] + [
                HumanMessage(content=state["customer_input"])
            ]
        }

    # Look up the order
    order_result = lookup_order.invoke({"order_id": order_id})

    # Store result as plain AIMessage — no ToolMessage needed
    return {
        **state,
        "order_data": order_result,
        "messages": state["messages"] + [
            HumanMessage(content=state["customer_input"]),
            AIMessage(content=f"Order lookup result for {order_id}:\n{order_result}")
        ]
    }


# ─── Node 4: Make Return Decision ─────────────────────────────
def return_decision_node(state: AgentState) -> AgentState:
    """Makes a structured return eligibility decision."""

    print("  [Node: return_decision]")

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""
You are a returns specialist for R Square Mart.
{SHARED_CONTEXT}

Based on the conversation and order data, make a structured return decision.
Rules:
- Electronics: eligible only within 7 days of purchase
- Groceries: never eligible
- Everything else: eligible within 30 days
- No order ID provided: needs_more_info, next_step: provide_order_id
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Make the return decision based on the above information.")
    ])

    decision: ReturnDecision = returns_llm.invoke(
        prompt.invoke({
            "history": state["messages"],
            "input": ""
        }).to_messages()
    )

    # Show structured decision in terminal
    print(f"\n  ┌─ Return Decision ──────────────────────")
    print(f"  │ Decision  : {decision.decision.upper()}")
    print(f"  │ Order ID  : {decision.order_id}")
    print(f"  │ Customer  : {decision.customer_name}")
    print(f"  │ Reason    : {decision.reason}")
    print(f"  │ Next Step : {decision.next_step}")
    print(f"  └────────────────────────────────────────")

    return {
        **state,
        "return_decision": decision.model_dump(),
        "reply": decision.message_to_customer,
        "messages": state["messages"] + [
            AIMessage(content=decision.message_to_customer)
        ],
        "is_complete": decision.next_step not in ["provide_order_id"]
    }


# ─── Node 5: Stock Agent ──────────────────────────────────────
def stock_node(state: AgentState) -> AgentState:
    """Handles stock and availability queries."""

    print("  [Node: stock]")

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""
You are a stock specialist for R Square Mart.
{SHARED_CONTEXT}
Use check_store_stock for specific items.
Use list_available_items for general availability.
Mention prices. Max 3 sentences.
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    messages = prompt.invoke({
        "input": state["customer_input"],
        "history": state["messages"]
    }).to_messages()

    response = llm_with_tools.invoke(messages)

    updated_messages = state["messages"] + [HumanMessage(content=state["customer_input"])]

    if response.tool_calls:
        updated_messages.append(response)

        tool_map = {
            "check_store_stock":    check_store_stock,
            "list_available_items": list_available_items
        }

        for tc in response.tool_calls:
            result = tool_map[tc["name"]].invoke(tc["args"])
            updated_messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )

        final_messages = prompt.invoke({
            "input": "",
            "history": updated_messages
        }).to_messages()

        final_response = llm_with_tools.invoke(final_messages)
        reply = final_response.content
        updated_messages.append(AIMessage(content=reply))

    else:
        reply = response.content
        updated_messages.append(AIMessage(content=reply))

    return {
        **state,
        "reply": reply,
        "messages": updated_messages,
        "is_complete": True
    }


# ─── Node 6: General Agent ────────────────────────────────────
def general_node(state: AgentState) -> AgentState:
    """Handles general queries — timings, policies, complaints."""

    print("  [Node: general]")

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""
You are a customer service agent for R Square Mart.
{SHARED_CONTEXT}
Answer store timings, policies, complaints, general queries.
Offer to escalate if needed. Max 3 sentences.
"""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    response = llm.invoke(
        prompt.invoke({
            "input": state["customer_input"],
            "history": state["messages"]
        }).to_messages()
    )

    reply = response.content

    return {
        **state,
        "reply": reply,
        "messages": state["messages"] + [
            HumanMessage(content=state["customer_input"]),
            AIMessage(content=reply)
        ],
        "is_complete": True
    }


# ════════════════════════════════════════════════════════════════
# CONDITIONAL EDGE FUNCTIONS
# These decide which node to go to next
# ════════════════════════════════════════════════════════════════

def route_after_router(state: AgentState) -> str:
    """After routing — where do we go?"""
    route = state.get("route", "general")

    if route == "returns":
        return "lookup_order"
    elif route == "stock":
        return "stock"
    else:
        return "general"


def route_after_lookup(state: AgentState) -> str:
    """After looking up order — was an order ID found?"""
    order_data = state.get("order_data", "")

    if order_data == "no_order_id":
        return "get_order_number"
    else:
        return "return_decision"


def route_after_decision(state: AgentState) -> str:
    """After making decision — are we done or need more info?"""
    decision = state.get("return_decision", {})
    next_step = decision.get("next_step", "")
    attempts  = state.get("order_attempts", 0)

    if next_step == "provide_order_id" and attempts < 2:
        return "get_order_number"
    else:
        return "end"


def route_after_get_order(state: AgentState) -> str:
    """After asking for order number — end this turn."""
    return "end"


# ════════════════════════════════════════════════════════════════
# BUILD THE GRAPH
# ════════════════════════════════════════════════════════════════

graph = StateGraph(AgentState)

# Add all nodes
graph.add_node("router",           router_node)
graph.add_node("lookup_order",     lookup_order_node)
graph.add_node("get_order_number", get_order_number_node)
graph.add_node("return_decision",  return_decision_node)
graph.add_node("stock",            stock_node)
graph.add_node("general",          general_node)

# Entry point — always start at router
graph.set_entry_point("router")

# After router — conditional branch
graph.add_conditional_edges(
    "router",
    route_after_router,
    {
        "lookup_order": "lookup_order",
        "stock":        "stock",
        "general":      "general"
    }
)

# After lookup — did we find an order ID?
graph.add_conditional_edges(
    "lookup_order",
    route_after_lookup,
    {
        "get_order_number": "get_order_number",
        "return_decision":  "return_decision"
    }
)

# After decision — done or ask again?
graph.add_conditional_edges(
    "return_decision",
    route_after_decision,
    {
        "get_order_number": "get_order_number",
        "end":              END
    }
)

# After asking for order number — end this turn
graph.add_conditional_edges(
    "get_order_number",
    route_after_get_order,
    {"end": END}
)

# Stock and general always end after their node
graph.add_edge("stock",   END)
graph.add_edge("general", END)

# Compile the graph
app = graph.compile()

print("LangGraph workflow compiled successfully.")


# ─── Save Conversation ────────────────────────────────────────
def save_conversation(messages: list):
    human_or_ai = [
        m for m in messages
        if isinstance(m, (HumanMessage, AIMessage)) and m.content
    ]

    if not human_or_ai:
        return

    os.makedirs("conversations", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename  = f"conversations/chat_{timestamp}.txt"

    with open(filename, "w") as f:
        f.write("R Square Mart - Customer Service Chat\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 40 + "\n\n")

        for m in human_or_ai:
            if isinstance(m, HumanMessage):
                f.write(f"Customer: {m.content}\n\n")
            elif isinstance(m, AIMessage) and "[Looked up order" not in m.content:
                f.write(f"R Square Mart: {m.content}\n\n")

    print(f"\nConversation saved to: {filename}")


# ─── Main Loop ────────────────────────────────────────────────
print("\n=================================")
print("   Welcome to R Square Mart      ")
print("   Customer Service Assistant    ")
print("   Type 'quit' to exit           ")
print("=================================\n")

# Persistent state across turns
all_messages = []

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        save_conversation(all_messages)
        print("Thank you for contacting R Square Mart. Goodbye!")
        break

    if user_input.strip() == "":
        continue

    # Build initial state for this turn
    current_state: AgentState = {
        "messages":       all_messages,
        "customer_input": user_input,
        "route":          "",
        "order_data":     "",
        "return_decision": {},
        "reply":          "",
        "is_complete":    False,
        "order_attempts": 0
    }

    # Run the graph
    result = app.invoke(current_state)

    # Update persistent message history
    all_messages = result["messages"]

    # Show the reply
    print(f"\nR Square Mart: {result['reply']}\n")