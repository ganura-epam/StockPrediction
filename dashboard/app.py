"""
Streamlit Dashboard for Stock Price Prediction
Main application entry point.
"""

import streamlit as st
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Page configuration
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/150x50/1f77b4/white?text=Stock+AI", use_column_width=True)
    st.title("Stock Price Predictor 📈")
    st.markdown("---")

    # Stock ticker input
    ticker = st.text_input("Enter Stock Ticker", value="AAPL", max_chars=10)
    ticker = ticker.upper().strip()

    # Navigation
    st.markdown("### Navigation")
    page = st.radio(
        "Select Page",
        ["🎯 Prediction", "📈 Historical Analysis", "⚠️ Risk Assessment", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Settings
    with st.expander("⚙️ Settings"):
        st.checkbox("Use GPU", value=True, key="use_gpu")
        st.slider("Confidence Level", 90, 99, 95, key="confidence_level")
        st.number_input("Sequence Length", 30, 90, 60, key="sequence_length")

    st.markdown("---")
    st.markdown("### Quick Stats")
    st.info(f"**Ticker:** {ticker}")

    st.markdown("---")
    st.caption("Built with ❤️ using TensorFlow & Streamlit")

# Main content area
if page == "🎯 Prediction":
    st.markdown('<h1 class="main-header">Next-Day Price Prediction</h1>', unsafe_allow_html=True)

    try:
        from pages import prediction
        prediction.show(ticker)
    except ImportError:
        st.error("Prediction page not found. Please ensure pages/prediction.py exists.")

        # Show placeholder
        st.info("👋 Welcome to the Stock Price Prediction Dashboard!")
        st.markdown("""
        This dashboard provides:
        - **Next-day price predictions** with confidence intervals
        - **Historical performance** analysis
        - **Risk assessment** metrics

        **To get started:**
        1. Enter a stock ticker in the sidebar (e.g., AAPL, GOOGL, MSFT)
        2. Select a page from the navigation
        3. View predictions and analysis

        **Note:** Make sure you have trained a model first using:
        ```bash
        python scripts/train_model.py --ticker AAPL --epochs 100
        ```
        """)

elif page == "📈 Historical Analysis":
    st.markdown('<h1 class="main-header">Historical Performance</h1>', unsafe_allow_html=True)

    try:
        from pages import historical
        historical.show(ticker)
    except ImportError:
        st.warning("Historical analysis page not yet implemented.")
        st.info("This page will show historical prediction accuracy, metrics, and error analysis.")

elif page == "⚠️ Risk Assessment":
    st.markdown('<h1 class="main-header">Risk Assessment</h1>', unsafe_allow_html=True)

    try:
        from pages import risk
        risk.show(ticker)
    except ImportError:
        st.warning("Risk assessment page not yet implemented.")
        st.info("This page will show VaR, Sharpe ratio, max drawdown, and other risk metrics.")

else:  # About page
    st.markdown('<h1 class="main-header">About This Project</h1>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎯 Overview")
        st.markdown("""
        A production-grade stock price prediction system using LSTM neural networks.

        **Key Features:**
        - Next-day price predictions
        - 95% confidence intervals
        - 15+ technical indicators
        - Risk assessment tools
        - Walk-forward backtesting
        """)

        st.markdown("### 🚀 Technology Stack")
        st.markdown("""
        - **Deep Learning:** TensorFlow/Keras LSTM
        - **Data:** yfinance API
        - **Features:** pandas-ta (technical indicators)
        - **Dashboard:** Streamlit + Plotly
        - **Risk:** Monte Carlo Dropout, VaR, Sharpe ratio
        """)

    with col2:
        st.markdown("### 📊 Model Architecture")
        st.markdown("""
        **LSTM Configuration:**
        - Input: 60 days × features
        - LSTM Layer 1: 128 units
        - LSTM Layer 2: 64 units
        - LSTM Layer 3: 32 units
        - Dense: 16 units (ReLU)
        - Output: 1 unit (Linear)
        - Dropout: 0.2

        **Training:**
        - Loss: Mean Squared Error
        - Optimizer: Adam
        - Callbacks: Early Stopping, LR Reduction
        """)

        st.markdown("### ⚠️ Disclaimer")
        st.warning("""
        This software is for **educational purposes only**.

        - Past performance ≠ future results
        - Predictions are inherently uncertain
        - Consult a financial advisor
        - Use at your own risk
        """)

    st.markdown("---")

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Model Version", "1.0.0")
    with col2:
        st.metric("Features", "35-40")
    with col3:
        st.metric("Target Accuracy", ">55%")
    with col4:
        st.metric("Prediction Horizon", "1 Day")

    st.markdown("---")

    st.markdown("### 📚 Documentation")
    st.markdown("""
    - [README.md](../README.md) - Project overview and setup
    - [projectplan.md](../projectplan.md) - Detailed implementation plan
    - [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md) - Current status

    **GitHub:** [Link to repository]
    """)

    st.markdown("### 🤝 Contributing")
    st.markdown("""
    Contributions are welcome! To contribute:
    1. Fork the repository
    2. Create a feature branch
    3. Make your changes
    4. Submit a pull request
    """)
