import streamlit as st


def sync_to_shared_state(widget_key: str, shared_key: str) -> None:
    """Copy a widget's boolean value into a shared session_state key."""
    st.session_state[shared_key] = bool(st.session_state.get(widget_key, False))

