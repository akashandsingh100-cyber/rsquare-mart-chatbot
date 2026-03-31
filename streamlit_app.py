import os
import re
import datetime
import streamlit as st
from typing import TypedDict, List, Annotated
import operator

import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END


# ─── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="R Square Mart — Customer Service",
    page_icon="🛒",
    layout="centered"
)


# ─── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #f0f2f5; }

    .chat-header {
        background: linear-gradient(135deg, #1F4E79, #2E75B6);
        color: white;
        padding: 20px 24px;
        border-radius: 12px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .chat-header h1 {
        font-size: 20px;
        font-weight: 600;
        margin: 0;
    }

    .chat-header p {
        font-size: 13px;
        opacity: 0.8;
        margin: 2px 0 0;
    }

    .user-bubble {
        background: #1F4E79;
        color: white;
        padding: 10px 16px;
        border-radius: 18px 18px 4px 18px;
        font-size: 14px;
        line-height: 1.5;
        display: inline-block;
        max-width: 80%;
        word-wrap: break-word;
        white-space: pre-wrap;
    }

    .bot-bubble {
        background: white;
        color: #1a1a18;
        padding: 10px 16px;
        border-radius: 18px 18px 18px 4px;
        font-size: 14px;
        line-height: 1.5;
        display: inline-block;
        max-width: 80%;
        word-wrap: break-word;
        white-space: pre-wrap;
        border: 1px solid #e5e5e3;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }

    .user-row {
        display: flex;
        justify-content: flex-end;
        margin: 6px 0;
    }

    .bot-row {
        display: flex;
        justify-content: flex-start;
        align-items: flex-end;
        gap: 8px;
        margin: 6px 0;
    }

    .bot-avatar {
        width: 30px;
        height: 30px;
        background: #1F4E79;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        flex-shrink: 0;
    }

    .step-badge {
        font-size: 11px;
        padding: 3px 10px;
        border-radius: 10px;
        background: #fff8e1;
        color: #f57f17;
        border: 1px solid #ffe082;
        display: inline-block;
        margin-top: 4px;
    }

    .node-trace {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 8px 12px;
        margin: 8px 0;
        font-size: 12px;
        color: #555;
    }

    .node-pill {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 11px;
        font-weight: 500;
        margin: 2px;
    }

    .stTextInput > div > div > input {
        border-radius: 24px !important;
        border: 1.5px solid #ddd !important;
        padding: 10px 18px !important;
        font-size: 14px !important;
    }

    .stTextInput > div > div > input:focus {
        border-color: #1F4E79 !important;
        box-shadow: 0 0 0 2px rgba(31,78,121,0.15) !important;
    }

    .stButton > button {
        border-radius: 24px !important;
        background: #1F4E79 !important;
        color: white !important;
        border: none !important;
        padding: 8px 20px !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        width: 100% !important;
    }

    .stButton > button:hover {
        background: #2E75B6 !important;
    }

    div[data-testid="stSidebarContent"] {
        background: white;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Data ────────────────────────────────────────────────
@st.cache_resource
def load_data():
    def load_orders(filepath):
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

    def load_stock(filepath):
        df = pd.read_excel(filepath)
        df["item_name"] = df["item_name"].astype(str).str.strip()
        df["category"]  = df["category"].astype(str).str.strip().str.lower()
        df["branch"]    = df["branch"].astype(str).str.strip().str.lower()
        df["in_stock"]  = df["in_stock"].astype(str).str.strip().str.lower()
        df["quantity"]  = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
        df["price"]     = pd.to_numeric(df["price"],    errors="coerce").fillna(0.0)
        return df.to_dict(orient="records")

    orders = load_orders("orders.xlsx")
    stock  = load_stock("stock.xlsx")
    return orders, stock

ORDERS, STOCK = load_data()


# ─── LLM Setup ────────────────────────────────────────────────
@st.cache_resource
def get_llm():
    return ChatAnthropic(model="anthropic/claude-sonnet-4.5", max_tokens=500)

llm = get_llm()


# ─── Helpers ──────────────────────────────────────────────────
def extract_order_id(text: str) -> str:
    numbers = re.findall(r'\b\d+\b', text)
    return numbers[0] if numbers else ""

SHARED_CONTEXT = """
R Square Mart — 3 branches: Downtown, Westside, Northgate
Open 7 days, 9am–10pm | Hotline: 1800-RSQUARE

Return Policy: 30 days (electronics: 7 days, groceries: no returns)
Refunds: 3–5 business days. Items must be unused in original packaging.
Exchange: Same rules. Higher price → pay difference. Lower price → store credit.
Store Credit: Never expires, any branch, no cash conversion.
"""

STEP_LABELS = {
    "need_order_id":           "Asking for order number",
    "order_not_found":         "Order not found",
    "order_verified":          "Order verified ✓",
    "awaiting_item_selection": "Select items to return",
    "items_selected":          "Items selected ✓",
    "refund_calculated":       "Refund calculated ✓",
    "manager_approved":        "Manager approved ✓",
    "awaiting_confirmation":   "Confirm to proceed",
    "completed":               "Return processed ✓",
    "cancelled":               "Return cancelled",
    "no_eligible_items":       "No eligible items",
}

NODE_LABELS = {
    "entry_router":          "Router",
    "verify_order":          "Verify order",
    "check_eligibility":     "Check eligibility",
    "item_selection":        "Item selection",
    "calculate_refund":      "Calculate refund",
    "manager_approval":      "Manager approval",
    "confirm_with_customer": "Confirm",
    "check_confirmation":    "Check confirmation",
    "process_return":        "Process return",
}


# ─── LangGraph State ──────────────────────────────────────────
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
    node_trace:         list


# ─── Nodes ────────────────────────────────────────────────────
def entry_router_node(state):
    return {**state, "node_trace": state.get("node_trace", []) + ["entry_router"]}

def route_from_entry(state):
    step = state.get("step", "")
    if step == "awaiting_item_selection":  return "item_selection"
    if step == "awaiting_confirmation":    return "check_confirmation"
    return "verify_order"

def verify_order_node(state):
    trace    = state.get("node_trace", []) + ["verify_order"]
    order_id = extract_order_id(state["customer_input"])

    if not order_id:
        for m in reversed(state["messages"]):
            if isinstance(m, HumanMessage):
                order_id = extract_order_id(m.content)
                if order_id:
                    break

    if not order_id:
        reply = "I'd be happy to help with your return. Could you please provide your order number?"
        return {**state, "reply": reply, "step": "need_order_id", "node_trace": trace,
                "messages": state["messages"] + [HumanMessage(content=state["customer_input"]), AIMessage(content=reply)]}

    order = ORDERS.get(str(order_id))
    if not order:
        reply = f"I couldn't find order {order_id}. Please double check and try again."
        return {**state, "reply": reply, "step": "order_not_found", "node_trace": trace,
                "messages": state["messages"] + [HumanMessage(content=state["customer_input"]), AIMessage(content=reply)]}

    return {**state, "order_id": str(order_id), "order_data": order,
            "step": "order_verified", "node_trace": trace,
            "messages": state["messages"] + [HumanMessage(content=state["customer_input"])]}

def check_eligibility_node(state):
    trace      = state.get("node_trace", []) + ["check_eligibility"]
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
            ineligible.append({**item, "reason": f"Electronics window expired ({days_since} days, limit 7)"})
        elif days_since > 30:
            ineligible.append({**item, "reason": f"Return window expired ({days_since} days, limit 30)"})
        else:
            eligible.append(item)

    if not eligible:
        reasons = "\n".join([f"• {i['name']}: {i['reason']}" for i in ineligible])
        reply   = f"Unfortunately none of your items are eligible:\n{reasons}\n\nIs there anything else I can help with?"
        return {**state, "all_eligible_items": [], "eligible_items": [], "ineligible_items": ineligible,
                "reply": reply, "step": "no_eligible_items", "node_trace": trace,
                "messages": state["messages"] + [AIMessage(content=reply)]}

    item_lines = "\n".join([f"{i+1}. {item['name']} — ${item['price']:.2f}" for i, item in enumerate(eligible)])
    ineligible_lines = ""
    if ineligible:
        ineligible_lines = "\n\nNot eligible:\n" + "\n".join([f"✗ {i['name']}: {i['reason']}" for i in ineligible])

    reply = (f"Eligible items for return on order {order['order_id']}:\n\n{item_lines}"
             f"{ineligible_lines}\n\nWhich items to return? Type number(s) or say 'all'.")

    return {**state, "all_eligible_items": eligible, "eligible_items": eligible,
            "ineligible_items": ineligible, "reply": reply,
            "step": "awaiting_item_selection", "node_trace": trace,
            "messages": state["messages"] + [AIMessage(content=reply)]}

def item_selection_node(state):
    trace      = state.get("node_trace", []) + ["item_selection"]
    eligible   = state["all_eligible_items"]
    user_input = state["customer_input"].strip().lower()
    selected   = []

    if "all" in user_input:
        selected = eligible
    else:
        for num in re.findall(r'\d+', user_input):
            idx = int(num) - 1
            if 0 <= idx < len(eligible):
                selected.append(eligible[idx])

    if not selected:
        item_lines = "\n".join([f"{i+1}. {item['name']} — ${item['price']:.2f}" for i, item in enumerate(eligible)])
        reply = f"I didn't catch that. Choose from:\n\n{item_lines}\n\nType number(s) or say 'all'."
        return {**state, "reply": reply, "step": "awaiting_item_selection", "node_trace": trace,
                "messages": state["messages"] + [HumanMessage(content=state["customer_input"]), AIMessage(content=reply)]}

    return {**state, "eligible_items": selected, "reply": "", "step": "items_selected",
            "node_trace": trace, "messages": state["messages"] + [HumanMessage(content=state["customer_input"])]}

def calculate_refund_node(state):
    trace         = state.get("node_trace", []) + ["calculate_refund"]
    refund_amount  = sum(item["price"] for item in state["eligible_items"])
    needs_approval = refund_amount > 200
    return {**state, "refund_amount": refund_amount, "needs_approval": needs_approval,
            "step": "refund_calculated", "node_trace": trace}

def manager_approval_node(state):
    trace = state.get("node_trace", []) + ["manager_approval"]
    return {**state, "manager_approved": True, "step": "manager_approved", "node_trace": trace}

def confirm_with_customer_node(state):
    trace      = state.get("node_trace", []) + ["confirm_with_customer"]
    order      = state["order_data"]
    eligible   = state["eligible_items"]
    ineligible = state.get("ineligible_items", [])

    eligible_lines   = "\n".join([f"✓ {item['name']} — ${item['price']:.2f}" for item in eligible])
    ineligible_lines = ("\n\nNot being returned:\n" + "\n".join([f"✗ {i['name']}" for i in ineligible])) if ineligible else ""
    approval_note    = "\n✓ High value return approved by manager\n" if state.get("manager_approved") else ""

    reply = (f"Return summary for Order {order['order_id']}:\n\n"
             f"Items:\n{eligible_lines}{ineligible_lines}{approval_note}\n\n"
             f"Total refund : ${state['refund_amount']:.2f}\n"
             f"Refund to    : {order['payment_method']}\n"
             f"Timeline     : 3–5 business days\n\n"
             f"Would you like to proceed? (yes / no)")

    return {**state, "reply": reply, "step": "awaiting_confirmation", "node_trace": trace,
            "messages": state["messages"] + [AIMessage(content=reply)]}

def check_confirmation_node(state):
    trace = state.get("node_trace", []) + ["check_confirmation"]
    return {**state, "node_trace": trace,
            "messages": state["messages"] + [HumanMessage(content=state["customer_input"])]}

def process_return_node(state):
    trace = state.get("node_trace", []) + ["process_return"]

    if "yes" not in state["customer_input"].lower():
        reply = "No problem, your return has been cancelled. Is there anything else I can help with?"
        return {**state, "reply": reply, "step": "cancelled", "node_trace": trace,
                "messages": state["messages"] + [HumanMessage(content=state["customer_input"]), AIMessage(content=reply)]}

    ref_number = f"RET-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    reply = (f"Your return has been processed!\n\n"
             f"Return Reference : {ref_number}\n"
             f"Order ID         : {state['order_id']}\n"
             f"Refund Amount    : ${state['refund_amount']:.2f}\n"
             f"Refund To        : {state['order_data']['payment_method']}\n"
             f"Timeline         : 3–5 business days\n\n"
             f"Bring items in original packaging to any branch. Reference: {ref_number}\n\n"
             f"Is there anything else I can help with?")

    return {**state, "return_reference": ref_number, "customer_confirmed": True,
            "reply": reply, "step": "completed", "node_trace": trace,
            "messages": state["messages"] + [HumanMessage(content=state["customer_input"]), AIMessage(content=reply)]}


# ─── Build Graph ──────────────────────────────────────────────
@st.cache_resource
def build_graph():
    wf = StateGraph(ReturnWorkflowState)
    wf.add_node("entry_router",          entry_router_node)
    wf.add_node("verify_order",          verify_order_node)
    wf.add_node("check_eligibility",     check_eligibility_node)
    wf.add_node("item_selection",        item_selection_node)
    wf.add_node("calculate_refund",      calculate_refund_node)
    wf.add_node("manager_approval",      manager_approval_node)
    wf.add_node("confirm_with_customer", confirm_with_customer_node)
    wf.add_node("check_confirmation",    check_confirmation_node)
    wf.add_node("process_return",        process_return_node)

    wf.set_entry_point("entry_router")
    wf.add_conditional_edges("entry_router",    route_from_entry,
        {"verify_order": "verify_order", "item_selection": "item_selection", "check_confirmation": "check_confirmation"})
    wf.add_conditional_edges("verify_order",    lambda s: "end" if s.get("step") in ["need_order_id","order_not_found"] else "check_eligibility",
        {"end": END, "check_eligibility": "check_eligibility"})
    wf.add_conditional_edges("check_eligibility", lambda s: "end" if s.get("step") in ["no_eligible_items","awaiting_item_selection"] else "calculate_refund",
        {"end": END, "calculate_refund": "calculate_refund"})
    wf.add_conditional_edges("item_selection",  lambda s: "end" if s.get("step") == "awaiting_item_selection" else "calculate_refund",
        {"end": END, "calculate_refund": "calculate_refund"})
    wf.add_conditional_edges("calculate_refund", lambda s: "manager_approval" if s.get("needs_approval") else "confirm_with_customer",
        {"manager_approval": "manager_approval", "confirm_with_customer": "confirm_with_customer"})
    wf.add_conditional_edges("manager_approval", lambda s: "confirm_with_customer" if s.get("manager_approved") else "end",
        {"confirm_with_customer": "confirm_with_customer", "end": END})
    wf.add_conditional_edges("confirm_with_customer", lambda s: "end", {"end": END})
    wf.add_conditional_edges("check_confirmation",    lambda s: "process_return", {"process_return": "process_return"})
    wf.add_edge("process_return", END)

    return wf.compile()

app_graph = build_graph()


# ─── Session State Init ───────────────────────────────────────
def init_session():
    defaults = {
        "chat_history":      [],   # list of {role, content, step, nodes}
        "messages":          [],   # LangChain message objects
        "workflow_step":     "",
        "order_id":          "",
        "order_data":        {},
        "all_eligible":      [],
        "eligible":          [],
        "ineligible":        [],
        "refund_amount":     0.0,
        "needs_approval":    False,
        "manager_approved":  False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─── Process Message ──────────────────────────────────────────
def process_message(user_input: str):
    current_state: ReturnWorkflowState = {
        "messages":           st.session_state.messages,
        "customer_input":     user_input,
        "order_id":           st.session_state.order_id,
        "order_data":         st.session_state.order_data,
        "all_eligible_items": st.session_state.all_eligible,
        "eligible_items":     st.session_state.eligible,
        "ineligible_items":   st.session_state.ineligible,
        "refund_amount":      st.session_state.refund_amount,
        "needs_approval":     st.session_state.needs_approval,
        "manager_approved":   st.session_state.manager_approved,
        "customer_confirmed": False,
        "return_reference":   "",
        "reply":              "",
        "step":               st.session_state.workflow_step,
        "node_trace":         [],
    }

    result = app_graph.invoke(current_state)

    # Save updated state
    st.session_state.messages         = result["messages"]
    st.session_state.workflow_step    = result.get("step", "")
    st.session_state.order_id         = result.get("order_id", "")
    st.session_state.order_data       = result.get("order_data", {})
    st.session_state.all_eligible     = result.get("all_eligible_items", [])
    st.session_state.eligible         = result.get("eligible_items", [])
    st.session_state.ineligible       = result.get("ineligible_items", [])
    st.session_state.refund_amount    = result.get("refund_amount", 0.0)
    st.session_state.needs_approval   = result.get("needs_approval", False)
    st.session_state.manager_approved = result.get("manager_approved", False)

    # Add to display history
    st.session_state.chat_history.append({
        "role":    "user",
        "content": user_input,
        "step":    "",
        "nodes":   []
    })
    st.session_state.chat_history.append({
        "role":    "bot",
        "content": result["reply"],
        "step":    result.get("step", ""),
        "nodes":   result.get("node_trace", [])
    })


# ══════════════════════════════════════════════════════════════
# UI LAYOUT
# ══════════════════════════════════════════════════════════════

# ─── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
  <div style="font-size:32px">🛒</div>
  <div>
    <h1>R Square Mart</h1>
    <p>🟢 Customer Service · Online</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Session Info")

    st.markdown(f"**Orders loaded:** {len(ORDERS)}")
    st.markdown(f"**Stock records:** {len(STOCK)}")

    if st.session_state.workflow_step:
        step_label = STEP_LABELS.get(st.session_state.workflow_step, st.session_state.workflow_step)
        st.markdown(f"**Current step:**")
        st.markdown(f"`{step_label}`")

    if st.session_state.order_id:
        st.markdown(f"**Active order:** `{st.session_state.order_id}`")

    if st.session_state.refund_amount > 0:
        st.markdown(f"**Refund amount:** `${st.session_state.refund_amount:.2f}`")

    st.divider()
    st.markdown("### 💬 Quick Messages")

    if st.button("↗ Return an item"):
        process_message("I want to return an item")
        st.rerun()

    if st.button("↗ Check stock"):
        process_message("Check stock availability")
        st.rerun()

    if st.button("↗ Store timings"):
        process_message("What are your store timings?")
        st.rerun()

    if st.button("↗ Return order 1001"):
        process_message("I want to return order 1001")
        st.rerun()

    st.divider()

    if st.button("🗑 Clear conversation"):
        for key in ["chat_history","messages","workflow_step","order_id","order_data",
                    "all_eligible","eligible","ineligible","refund_amount","needs_approval","manager_approved"]:
            del st.session_state[key]
        st.rerun()


# ─── Welcome message ──────────────────────────────────────────
if not st.session_state.chat_history:
    st.markdown("""
    <div style="text-align:center;padding:40px 20px;color:#888">
        <div style="font-size:48px;margin-bottom:12px">👋</div>
        <div style="font-size:16px;font-weight:500;color:#333;margin-bottom:8px">Welcome to R Square Mart!</div>
        <div style="font-size:14px;line-height:1.6">I can help you with returns, exchanges,<br>stock availability, and general queries.</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Chat History ─────────────────────────────────────────────
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="user-row">
            <div class="user-bubble">{msg['content']}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        step_html = ""
        if msg["step"] and msg["step"] in STEP_LABELS:
            step_html = f'<div><span class="step-badge">{STEP_LABELS[msg["step"]]}</span></div>'

        nodes_html = ""
        if msg["nodes"]:
            pills = " ".join([f'<span class="node-pill">{NODE_LABELS.get(n, n)}</span>' for n in msg["nodes"]])
            nodes_html = f'<div class="node-trace">Nodes ran: {pills}</div>'

        st.markdown(f"""
        <div class="bot-row">
            <div class="bot-avatar">🛒</div>
            <div>
                <div class="bot-bubble">{msg['content']}</div>
                {step_html}
                {nodes_html}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─── Input ────────────────────────────────────────────────────
st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            label="message",
            placeholder="Type your message...",
            label_visibility="collapsed"
        )
    with col2:
        submitted = st.form_submit_button("Send")

if submitted and user_input.strip():
    process_message(user_input.strip())
    st.rerun()