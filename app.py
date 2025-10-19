import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
import time
from openai import OpenAI

# Compatibility shim so existing code using openai.ChatCompletion.create works with openai>=1.0.0.
# The shim calls the new OpenAI client (client.chat.completions.create) and returns a minimal
# dict shaped like the old response: {'choices': [{'message': {'content': ...}}]}
class _ChatCompletionShim:
    @staticmethod
    def create(*, model=None, messages=None, temperature=None, max_tokens=None, **kwargs):
        # pick up API key set earlier in the module (generate_response sets openai.api_key)
        api_key = getattr(openai, "api_key", None) or os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        # Extract the assistant content from the new response object, with fallbacks.
        content = ""
        try:
            choice = resp.choices[0]
            # new SDK message may be dict-like or have attributes
            msg = getattr(choice, "message", None) or (choice.get("message") if isinstance(choice, dict) else None)
            if msg is None:
                # fallback to text or string representation
                content = getattr(choice, "text", None) or str(choice)
            else:
                # try dict-like access first, then attribute
                if isinstance(msg, dict):
                    content = msg.get("content", "")
                else:
                    content = getattr(msg, "content", "") or ""
        except Exception:
            # last resort: stringify whole response
            content = str(resp)
        return {"choices": [{"message": {"content": content}}]}

# Attach shim to the openai module so the rest of the file can remain unchanged.
setattr(openai, "ChatCompletion", _ChatCompletionShim)
import random
# import OpenAI exceptions; some linters or environments can't resolve openai.error,
# so try accessing them from the openai module and fall back to simple exception classes if unavailable
try:
    # Attempt to get the exception classes from openai.error without a direct import,
    # which avoids "could not be resolved" linter errors in some environments.
    err_mod = getattr(openai, "error", None)
    if err_mod is not None:
        RateLimitError = getattr(err_mod, "RateLimitError")
        OpenAIError = getattr(err_mod, "OpenAIError")
    else:
        raise AttributeError("openai.error not found")
except Exception:
    # lightweight fallback exceptions so error handling later in the file still works
    class RateLimitError(Exception):
        pass

    class OpenAIError(Exception):
        pass

from dotenv import load_dotenv
load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Simple Q&A Chatbot With OPENAI"

## Prompt Template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful massistant . Please  repsonse to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,api_key,engine,temperature,max_tokens):
    openai.api_key = api_key

    # try invoking the API with retries on transient rate-limit errors
    max_retries = 3
    backoff_base = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            resp = openai.ChatCompletion.create(
                model=engine,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Please respond to the user queries."},
                    {"role": "user", "content": question}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            answer = resp['choices'][0]['message']['content'].strip()
            return answer
        except RateLimitError as e:
            # If quota is insufficient, return a clear message (do not retry)
            err_text = str(e).lower()
            if 'insufficient_quota' in err_text or 'quota' in err_text:
                return ("OpenAI error: insufficient quota — please check your plan and billing "
                        "details at https://platform.openai.com/account/usage")
            # Otherwise treat as transient and retry with exponential backoff
            if attempt < max_retries:
                sleep_time = backoff_base * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                time.sleep(sleep_time)
                continue
            return f"OpenAI rate limit or quota error after {max_retries} attempts: {e}"
        except OpenAIError as e:
            # API-level errors from OpenAI library
            return f"OpenAI API error: {e}"
        except Exception as e:
            # catch-all to avoid crashing the app and show an informative message
            return f"An error occurred while generating the response: {e}"

## #Title of the app
st.title("Enhanced Q&A Chatbot With OpenAI")



## Sidebar for settings
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter your Open AI API Key:",type="password")

## Select the OpenAI model
engine=st.sidebar.selectbox("Select Open AI model",["gpt-4o","gpt-4-turbo","gpt-4"])

## Adjust response parameter
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=300, value=150)

## MAin interface for user input
st.write("Goe ahead and ask any question")
user_input=st.text_input("You:")

if user_input and api_key:
    response=generate_response(user_input,api_key,engine,temperature,max_tokens)
    st.write(response)

elif user_input:
    st.warning("Please enter the OOpen AI API Key in the sidebar")
else:
    st.write("Please provide the user input")



    