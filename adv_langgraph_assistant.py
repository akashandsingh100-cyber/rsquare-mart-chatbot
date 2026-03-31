import os
import re
import datetime
from typing import TypedDict, List, Annotated, Literal
import operator

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
import pandas as pd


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
                "name":     str(row["item_name"]),
                "category": str(row["category"]).lower(),
                "price":    float(row["price"])
            })

        orders[order_id_str] = {
            "order_id":       order_id_str,
            "customer_name":  str(first_row["customer_name"]),
            "date_purchased": str(first_row["date_purchased"])[:10],
            "items":          items,
            "total":          float(first_row["total"]),
            "payment_method": str(first_row["payment_method"]),
            "status":         str(first_row["status"])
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
    df["price"]     = pd.to_numeric(df["price"],    errors="coerce").fillna(0.0)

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


# ─── LLM Setup ────────────────────────────────────────────────
llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=500
)

router_llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=10
)


# ─── Helper ───────────────────────────────────────────────────
def extract_order_id(text: str) -> str:
    numbers = re.findall(r'\b\d+\b', text)
    if numbers:
        return numbers[0]
    return ""


# ─── Shared Context ───────────────────────────────────────────
SHARED_CONTEXT = """
R Square Mart — 3 branches: Downtown, Westside, Northgate
Open 7 days, 9am–10pm | Hotline: 1800-RSQUARE

Return Policy: 30 days (electronics: 7 days, groceries: no returns)
Refunds: 3–5 business days. Items must be unused in original packaging.
Exchange: Same rules. Higher price → pay difference. Lower price → store credit.
Store Credit: Never expires, any branch, no cash conversion.
"""


# ─── State ────────────────────────────────────────────────────
class ReturnWorkflowState(TypedDict):
    messages:           Annotated[List[BaseMessage], operator.add]
    customer_input:     str
    order_id:           str
    order_data:         dict
    all_eligible_items: list
    eligible_items:     list
    ineligible_items:   list
    refund_amount:      float
    needs_approval:     bool
    manager_approved:   bool
    customer_confirmed: bool
    return_reference:   str
    reply:              str
    step:               str


# ════════════════════════════════════════════════════════════════
# NODES
# ════════════════════════════════════════════════════════════════

# ─── Node 1: Verify Order ─────────────────────────────────────
def verify_order_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("\n  [Step 1: Verifying order...]")

    order_id = extract_order_id(state["customer_input"])

    if not order_id:
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                order_id = extract_order_id(message.content)
                if order_id:
                    break

    if not order_id:
        reply = "I'd be happy to help with your return. Could you please provide your order number?"
        return {
            **state,
            "reply": reply,
            "step":  "need_order_id",
            "messages": state["messages"] + [
                HumanMessage(content=state["customer_input"]),
                AIMessage(content=reply)
            ]
        }

    order = ORDERS.get(str(order_id))

    if not order:
        reply = f"I couldn't find order {order_id}. Please double check and try again."
        return {
            **state,
            "reply": reply,
            "step":  "order_not_found",
            "messages": state["messages"] + [
                HumanMessage(content=state["customer_input"]),
                AIMessage(content=reply)
            ]
        }

    print(f"  [Order {order_id} found — Customer: {order['customer_name']}]")

    return {
        **state,
        "order_id":   str(order_id),
        "order_data": order,
        "step":       "order_verified",
        "messages":   state["messages"] + [
            HumanMessage(content=state["customer_input"])
        ]
    }


# ─── Node 2: Check Eligibility ────────────────────────────────
def check_eligibility_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Step 2: Checking eligibility...]")

    order      = state["order_data"]
    today      = datetime.datetime.now()
    purchased  = datetime.datetime.strptime(order["date_purchased"], "%Y-%m-%d")
    days_since = (today - purchased).days

    eligible   = []
    ineligible = []

    for item in order["items"]:
        if item["category"] == "grocery":
            ineligible.append({**item, "reason": "Groceries cannot be returned"})
        elif item["category"] == "electronics" and days_since > 7:
            ineligible.append({**item, "reason": f"Electronics return window expired ({days_since} days ago, limit is 7 days)"})
        elif days_since > 30:
            ineligible.append({**item, "reason": f"Return window expired ({days_since} days ago, limit is 30 days)"})
        else:
            eligible.append(item)

    print(f"  [Eligible: {len(eligible)} | Ineligible: {len(ineligible)}]")

    if not eligible:
        reasons = "\n".join([f"  - {i['name']}: {i['reason']}" for i in ineligible])
        reply   = f"Unfortunately none of your items are eligible for return:\n{reasons}\n\nIs there anything else I can help you with?"
        return {
            **state,
            "all_eligible_items": [],
            "eligible_items":     [],
            "ineligible_items":   ineligible,
            "reply": reply,
            "step":  "no_eligible_items",
            "messages": state["messages"] + [AIMessage(content=reply)]
        }

    # Show numbered list and ask which items to return
    item_lines = "\n".join([
        f"  {i+1}. {item['name']} — ${item['price']:.2f}"
        for i, item in enumerate(eligible)
    ])

    ineligible_lines = ""
    if ineligible:
        ineligible_lines = "\n\nNot eligible:\n" + "\n".join([
            f"  ✗ {i['name']}: {i['reason']}"
            for i in ineligible
        ])

    reply = (
        f"I found the following eligible items for return on order {order['order_id']}:\n\n"
        f"{item_lines}"
        f"{ineligible_lines}\n\n"
        f"Which items would you like to return? "
        f"Type the number(s) (e.g. '1' or '1, 2') or say 'all'."
    )

    return {
        **state,
        "all_eligible_items": eligible,
        "eligible_items":     eligible,
        "ineligible_items":   ineligible,
        "reply":              reply,
        "step":               "awaiting_item_selection",
        "messages":           state["messages"] + [AIMessage(content=reply)]
    }


# ─── Node 2b: Item Selection ──────────────────────────────────
def item_selection_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Step 2b: Processing item selection...]")

    eligible   = state["all_eligible_items"]
    user_input = state["customer_input"].strip().lower()
    selected   = []

    if "all" in user_input:
        selected = eligible
    else:
        numbers = re.findall(r'\d+', user_input)
        for num in numbers:
            index = int(num) - 1
            if 0 <= index < len(eligible):
                selected.append(eligible[index])

    if not selected:
        item_lines = "\n".join([
            f"  {i+1}. {item['name']} — ${item['price']:.2f}"
            for i, item in enumerate(eligible)
        ])
        reply = (
            f"I didn't quite catch that. Please choose from:\n\n"
            f"{item_lines}\n\n"
            f"Type the number(s) to return, or say 'all'."
        )
        return {
            **state,
            "reply": reply,
            "step":  "awaiting_item_selection",
            "messages": state["messages"] + [
                HumanMessage(content=state["customer_input"]),
                AIMessage(content=reply)
            ]
        }

    print(f"  [Customer selected {len(selected)} item(s)]")

    return {
        **state,
        "eligible_items": selected,
        "reply":          "",
        "step":           "items_selected",
        "messages":       state["messages"] + [
            HumanMessage(content=state["customer_input"])
        ]
    }


# ─── Node 3: Calculate Refund ─────────────────────────────────
def calculate_refund_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Step 3: Calculating refund...]")

    refund_amount  = sum(item["price"] for item in state["eligible_items"])
    needs_approval = refund_amount > 200

    print(f"  [Refund: ${refund_amount:.2f} | Needs approval: {needs_approval}]")

    return {
        **state,
        "refund_amount":  refund_amount,
        "needs_approval": needs_approval,
        "step":           "refund_calculated"
    }


# ─── Node 4: Manager Approval ─────────────────────────────────
def manager_approval_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print(f"  [Step 4: High value return ${state['refund_amount']:.2f} — manager approval...]")

    simulated_approval = True

    if simulated_approval:
        print("  [Manager approved ✓]")
        return {
            **state,
            "manager_approved": True,
            "step":             "manager_approved"
        }
    else:
        reply = (
            "Your return requires manager approval due to the high value. "
            "Our team will contact you within 24 hours."
        )
        return {
            **state,
            "manager_approved": False,
            "reply": reply,
            "step":  "manager_rejected",
            "messages": state["messages"] + [AIMessage(content=reply)]
        }


# ─── Node 5: Confirm With Customer ────────────────────────────
def confirm_with_customer_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Step 5: Confirming with customer...]")

    order      = state["order_data"]
    eligible   = state["eligible_items"]
    ineligible = state.get("ineligible_items", [])

    eligible_lines = "\n".join([
        f"  ✓ {item['name']} — ${item['price']:.2f}"
        for item in eligible
    ])

    ineligible_lines = ""
    if ineligible:
        ineligible_lines = "\n\nNot being returned:\n" + "\n".join([
            f"  ✗ {item['name']}"
            for item in ineligible
        ])

    approval_note = ""
    if state.get("manager_approved"):
        approval_note = "\n✓ High value return approved by manager\n"

    reply = (
        f"Here is your return summary for Order {order['order_id']}:\n\n"
        f"Items to return:\n{eligible_lines}"
        f"{ineligible_lines}"
        f"{approval_note}\n\n"
        f"Total refund : ${state['refund_amount']:.2f}\n"
        f"Refund to    : {order['payment_method']}\n"
        f"Timeline     : 3-5 business days\n\n"
        f"Would you like to proceed? (yes / no)"
    )

    return {
        **state,
        "reply": reply,
        "step":  "awaiting_confirmation",
        "messages": state["messages"] + [AIMessage(content=reply)]
    }


# ─── Node 6: Check Confirmation ───────────────────────────────
def check_confirmation_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Checking customer confirmation...]")
    return {
        **state,
        "messages": state["messages"] + [
            HumanMessage(content=state["customer_input"])
        ]
    }


# ─── Node 7: Process Return ───────────────────────────────────
def process_return_node(state: ReturnWorkflowState) -> ReturnWorkflowState:
    print("  [Step 6: Processing return...]")

    customer_said_yes = "yes" in state["customer_input"].lower()

    if not customer_said_yes:
        reply = "No problem, your return has been cancelled. Is there anything else I can help you with?"
        return {
            **state,
            "reply": reply,
            "step":  "cancelled",
            "messages": state["messages"] + [
                HumanMessage(content=state["customer_input"]),
                AIMessage(content=reply)
            ]
        }

    ref_number = f"RET-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"

    print(f"  [Return reference: {ref_number}]")
    print(f"  [Writing to database...]")
    print(f"  [Updating inventory...]")
    print(f"  [Sending confirmation email...]")
    print(f"  [Complete ✓]")

    reply = (
        f"Your return has been successfully processed!\n\n"
        f"Return Reference : {ref_number}\n"
        f"Order ID         : {state['order_id']}\n"
        f"Refund Amount    : ${state['refund_amount']:.2f}\n"
        f"Refund To        : {state['order_data']['payment_method']}\n"
        f"Timeline         : 3-5 business days\n\n"
        f"Please bring items in original packaging to any R Square Mart branch "
        f"and show reference: {ref_number}\n\n"
        f"Is there anything else I can help you with?"
    )

    return {
        **state,
        "return_reference":   ref_number,
        "customer_confirmed": True,
        "reply":              reply,
        "step":               "completed",
        "messages": state["messages"] + [
            HumanMessage(content=state["customer_input"]),
            AIMessage(content=reply)
        ]
    }


# ════════════════════════════════════════════════════════════════
# CONDITIONAL EDGE FUNCTIONS
# ════════════════════════════════════════════════════════════════

def after_verify(state: ReturnWorkflowState) -> str:
    step = state.get("step", "")
    if step in ["need_order_id", "order_not_found"]:
        return "end"
    return "check_eligibility"


def after_eligibility(state: ReturnWorkflowState) -> str:
    step = state.get("step", "")
    if step == "no_eligible_items":
        return "end"
    return "end_wait_selection"


def after_item_selection(state: ReturnWorkflowState) -> str:
    step = state.get("step", "")
    if step == "awaiting_item_selection":
        return "end"
    return "calculate_refund"


def after_refund(state: ReturnWorkflowState) -> str:
    if state.get("needs_approval"):
        return "manager_approval"
    return "confirm_with_customer"


def after_approval(state: ReturnWorkflowState) -> str:
    if state.get("manager_approved"):
        return "confirm_with_customer"
    return "end"


def after_confirm(state: ReturnWorkflowState) -> str:
    return "end"


def after_check_confirmation(state: ReturnWorkflowState) -> str:
    return "process_return"


# ════════════════════════════════════════════════════════════════
# BUILD THE GRAPH
# ════════════════════════════════════════════════════════════════

workflow = StateGraph(ReturnWorkflowState)

workflow.add_node("verify_order",           verify_order_node)
workflow.add_node("check_eligibility",      check_eligibility_node)
workflow.add_node("item_selection",         item_selection_node)
workflow.add_node("calculate_refund",       calculate_refund_node)
workflow.add_node("manager_approval",       manager_approval_node)
workflow.add_node("confirm_with_customer",  confirm_with_customer_node)
workflow.add_node("check_confirmation",     check_confirmation_node)
workflow.add_node("process_return",         process_return_node)

workflow.set_entry_point("verify_order")

workflow.add_conditional_edges(
    "verify_order",
    after_verify,
    {
        "end":               END,
        "check_eligibility": "check_eligibility"
    }
)

workflow.add_conditional_edges(
    "check_eligibility",
    after_eligibility,
    {
        "end":               END,
        "end_wait_selection": END
    }
)

workflow.add_conditional_edges(
    "item_selection",
    after_item_selection,
    {
        "end":              END,
        "calculate_refund": "calculate_refund"
    }
)

workflow.add_conditional_edges(
    "calculate_refund",
    after_refund,
    {
        "manager_approval":      "manager_approval",
        "confirm_with_customer": "confirm_with_customer"
    }
)

workflow.add_conditional_edges(
    "manager_approval",
    after_approval,
    {
        "confirm_with_customer": "confirm_with_customer",
        "end":                   END
    }
)

workflow.add_conditional_edges(
    "confirm_with_customer",
    after_confirm,
    {"end": END}
)

workflow.add_conditional_edges(
    "check_confirmation",
    after_check_confirmation,
    {"process_return": "process_return"}
)

workflow.add_edge("process_return", END)

app = workflow.compile()
print("LangGraph return workflow compiled successfully.")


# ─── Save Conversation ────────────────────────────────────────
def save_conversation(messages: list):
    human_or_ai = [
        m for m in messages
        if isinstance(m, (HumanMessage, AIMessage))
        and m.content
        and "[" not in m.content[:5]
    ]

    if not human_or_ai:
        return

    os.makedirs("conversations", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename  = f"conversations/return_{timestamp}.txt"

    with open(filename, "w") as f:
        f.write("R Square Mart - Return Workflow Chat\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 40 + "\n\n")

        for m in human_or_ai:
            if isinstance(m, HumanMessage):
                f.write(f"Customer      : {m.content}\n\n")
            elif isinstance(m, AIMessage):
                f.write(f"R Square Mart : {m.content}\n\n")

    print(f"\nConversation saved to: {filename}")


# ════════════════════════════════════════════════════════════════
# MAIN LOOP
# ════════════════════════════════════════════════════════════════

print("\n=================================")
print("   R Square Mart                 ")
print("   Advanced Return Workflow      ")
print("   Type 'quit' to exit           ")
print("=================================\n")

all_messages         = []
workflow_step        = ""
current_order_id     = ""
current_order_data   = {}
current_all_eligible = []
current_eligible     = []
current_ineligible   = []
current_refund       = 0.0
current_needs_approval   = False
current_manager_approved = False

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        save_conversation(all_messages)
        print("Thank you for contacting R Square Mart. Goodbye!")
        break

    if user_input.strip() == "":
        continue

    # Route to correct entry point based on workflow step
    if workflow_step == "awaiting_confirmation":
        entry = "check_confirmation"
    elif workflow_step == "awaiting_item_selection":
        entry = "item_selection"
    else:
        entry = "verify_order"

    current_state: ReturnWorkflowState = {
        "messages":           all_messages,
        "customer_input":     user_input,
        "order_id":           current_order_id,
        "order_data":         current_order_data,
        "all_eligible_items": current_all_eligible,
        "eligible_items":     current_eligible,
        "ineligible_items":   current_ineligible,
        "refund_amount":      current_refund,
        "needs_approval":     current_needs_approval,
        "manager_approved":   current_manager_approved,
        "customer_confirmed": False,
        "return_reference":   "",
        "reply":              "",
        "step":               workflow_step
    }

    result = app.invoke(
        current_state,
        config={"configurable": {"thread_id": "return_workflow"}}
    )

    all_messages             = result["messages"]
    workflow_step            = result.get("step", "")
    current_order_id         = result.get("order_id", "")
    current_order_data       = result.get("order_data", {})
    current_all_eligible     = result.get("all_eligible_items", [])
    current_eligible         = result.get("eligible_items", [])
    current_ineligible       = result.get("ineligible_items", [])
    current_refund           = result.get("refund_amount", 0.0)
    current_needs_approval   = result.get("needs_approval", False)
    current_manager_approved = result.get("manager_approved", False)

    print(f"\nR Square Mart: {result['reply']}\n")