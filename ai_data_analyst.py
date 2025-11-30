import tempfile
import csv
import sys
import os
import time
from typing import List, Tuple, Optional, Any

import streamlit as st
import pandas as pd
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.models.google import Gemini
from agno.tools.duckdb import DuckDbTools
from agno.tools.pandas import PandasTools
import openai
import google.generativeai as genai

# Auto-run with streamlit if executed as a script
if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if not get_script_run_ctx():
            try:
                from streamlit.web import cli as stcli
            except ImportError:
                # Fallback for older streamlit versions or different install structures
                try:
                    from streamlit import cli as stcli
                except ImportError:
                    sys.exit("Could not import streamlit cli.")
            
            sys.argv = ["streamlit", "run", sys.argv[0]]
            sys.exit(stcli.main())
    except ImportError:
        pass

# Function to preprocess and save the uploaded file
@st.cache_data(ttl="2h")
def preprocess_and_save(file: Any) -> Tuple[Optional[str], Optional[List[str]], Optional[pd.DataFrame]]:
    try:
        # Read the uploaded file into a DataFrame
        if file.name.endswith('.csv'):
            df = pd.read_csv(file, encoding='utf-8', na_values=['NA', 'N/A', 'missing'])
        elif file.name.endswith('.xlsx'):
            df = pd.read_excel(file, na_values=['NA', 'N/A', 'missing'])
        else:
            st.error("Unsupported file format. Please upload a CSV or Excel file.")
            return None, None, None
        
        # Ensure string columns are properly quoted
        for col in df.select_dtypes(include=['object']):
            df[col] = df[col].astype(str).replace({r'"': '""'}, regex=True)
        
        # Parse dates and numeric columns
        for col in df.columns:
            if 'date' in col.lower():
                df[col] = pd.to_datetime(df[col], errors='coerce')
            elif df[col].dtype == 'object':
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    # Keep as is if conversion fails
                    pass
        
        # Create a temporary file to save the preprocessed data
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            temp_path = temp_file.name
            # Save the DataFrame to the temporary CSV file with quotes around string fields
            df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)
        
        return temp_path, df.columns.tolist(), df  # Return the DataFrame as well
    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None, None, None

@st.cache_resource
def get_agent(provider: str, model_id: str, api_key: str, temp_path: str, df: pd.DataFrame) -> Agent:
    # Initialize DuckDbTools
    duckdb_tools = DuckDbTools()
    
    # Load the CSV file into DuckDB as a table
    duckdb_tools.load_local_csv_to_table(
        path=temp_path,
        table="uploaded_data",
    )
    
    # Initialize the Agent based on provider
    if provider == "OpenAI":
        model = OpenAIChat(id=model_id, api_key=api_key)
    else:
        model = Gemini(id=model_id, api_key=api_key)
        
    # Initialize PandasTools and register the DataFrame
    # Disable create_pandas_dataframe to prevent the agent from trying to load files
    pandas_tools = PandasTools(enable_create_pandas_dataframe=False)
    pandas_tools.dataframes["uploaded_data"] = df

    return Agent(
        model=model,
        tools=[duckdb_tools, pandas_tools],
        system_message="""You are an expert data analyst. 
        1. The data is ALREADY loaded into a DuckDB table named 'uploaded_data' and a pandas DataFrame named 'uploaded_data'.
        2. DO NOT try to load data from files (like read_csv). Use the existing 'uploaded_data' table/dataframe.
        3. Use the 'uploaded_data' table to answer user queries using DuckDB tools.
        4. If you need to perform data manipulation or plotting that SQL cannot handle, use PandasTools with the dataframe name 'uploaded_data'.
        5. When using PandasTools, ALWAYS ensure you import pandas correctly: `import pandas as pd`.
        6. NEVER use `pandas.pd.DataFrame`. Use `pd.DataFrame`.
        7. Provide clear and concise answers with the results.""",
        markdown=True,
    )

@st.cache_data(ttl="1h")
def get_openai_models(api_key: str) -> List[str]:
    try:
        client = openai.OpenAI(api_key=api_key)
        models = client.models.list()
        return [model.id for model in models.data if "gpt" in model.id]
    except Exception:
        return ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]

@st.cache_data(ttl="1h")
def get_gemini_models(api_key: str) -> List[str]:
    try:
        genai.configure(api_key=api_key)
        models = genai.list_models()
        return [model.name.replace("models/", "") for model in models if "generateContent" in model.supported_generation_methods]
    except Exception:
        return ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro"]

# Streamlit app
st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")

st.title("📊 AI Data Analyst Agent")
st.markdown("Analyze your data with AI-powered insights")

# Initialize session state for history
if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar for Instructions
with st.sidebar:
    st.header("How to use")
    st.markdown("""
    1. **Enter API Key**: Enter your OpenAI or Google Gemini API key in the Configuration section.
    2. **Select Model**: Choose a model from the dropdown.
    3. **Upload Data**: Upload a CSV or Excel file.
    4. **Ask Questions**: Enter your query about the data and click 'Submit Query'.
    5. **Review**: See the generated insights and execution time.
    """)

# Main Area Configuration
with st.expander("Configuration", expanded=True):
    col1, col2 = st.columns(2)
    
    with col1:
        # Provider Selection
        provider = st.selectbox(
            "Select Provider",
            ["OpenAI", "Google Gemini"],
            key="provider_selector"
        )
        
        # API Key Input
        if provider == "OpenAI":
            api_key_label = "Enter your OpenAI API key:"
        else:
            api_key_label = "Enter your Google Gemini API key:"
            
        api_key = st.text_input(api_key_label, type="password", key="api_key_input")
        
        if api_key:
            st.session_state.api_key = api_key
            st.session_state.provider = provider
    
    with col2:
        if api_key:
            # Fetch models based on provider
            if provider == "OpenAI":
                available_models = get_openai_models(api_key)
            else:
                available_models = get_gemini_models(api_key)
                
            model_id = st.selectbox(
                "Select Model",
                available_models,
                key="model_selector"
            )
            st.session_state.model_id = model_id
            st.success("API key configured and models fetched!")
        else:
            st.info("Please enter your API key to fetch models.")

# File upload widget
st.subheader("Upload File")
uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is not None and "api_key" in st.session_state:
    # Preprocess and save the uploaded file
    temp_path, columns, df = preprocess_and_save(uploaded_file)
    
    if temp_path and columns and df is not None:
        # Display the uploaded data as a table
        with st.expander("View Uploaded Data"):
            st.write("Uploaded Data:")
            st.dataframe(df)
            st.write("Uploaded columns:", columns)
        
        # Get the cached agent
        data_analyst_agent = get_agent(
            provider=st.session_state.provider,
            model_id=st.session_state.model_id,
            api_key=st.session_state.api_key,
            temp_path=temp_path,
            df=df
        )
        
        # Main query input widget
        st.subheader("Analyze Data")
        user_query = st.text_area("Ask a query about the data:", height=100)
        
        if st.button("Submit Query", type="primary"):
            if user_query.strip() == "":
                st.warning("Please enter a query.")
            else:
                try:
                    # Show loading spinner while processing
                    with st.spinner('Processing your query...'):
                        start_time = time.time()
                        
                        # Get the response from the agent
                        response = data_analyst_agent.run(user_query)
                        
                        end_time = time.time()
                        duration = end_time - start_time

                        # Extract the content from the response object
                        if hasattr(response, 'content'):
                            response_content = response.content
                        else:
                            response_content = str(response)
                            
                        # Add to history
                        st.session_state.history.append({
                            "query": user_query,
                            "response": response_content,
                            "duration": duration
                        })

                    # Display the response in Streamlit
                    st.markdown(response_content)
                    st.caption(f"Execution time: {duration:.2f} seconds")
                
                    
                except Exception as e:
                    st.error(f"Error generating response from the agent: {e}")
                    st.error("Please try rephrasing your query or check if the data format is correct.")

# Query History
if "history" in st.session_state and st.session_state.history:
    st.divider()
    st.subheader("Query History")
    for i, item in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Q: {item['query']} ({item['duration']:.2f}s)"):
            st.markdown(item['response'])