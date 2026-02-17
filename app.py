""" Basic Agent Evaluation Runner"""
import re
import os
import uuid
import inspect
import gradio as gr
import requests
import pandas as pd
from langchain_core.messages import HumanMessage
from agent import build_graph , generate_answer
from observability import (
    init_observability,
    create_trace_config,
    verify_setup,
    shutdown_observability,
)



# (Keep Constants as is)
# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

# --- Basic Agent Definition ---
# ----- THIS IS WERE YOU CAN BUILD WHAT YOU WANT ------


class BasicAgent:
    """A langgraph agent."""
    def __init__(self):
        self.graph = build_graph()
        self.session_id = str(uuid.uuid4())  # Unique session per agent instance

    def __call__(
        self,
        question: str,
        user_id: str = None,
        task_id: str = None,
        tags: list = None,
    ) -> str:
        """
        Execute agent with full observability tracing.
        
        Args:
            question: The question to answer
            user_id: Optional user identifier for trace filtering
            task_id: Optional task ID for metadata
            tags: Optional tags for filtering traces
        """
        messages = [HumanMessage(content=question)]
        
        # Create Langfuse trace config for this run
        config = create_trace_config(
            user_id=user_id,
            session_id=self.session_id,
            tags=tags or ["gaia", "langgraph"],
            metadata={
                "task_id": task_id,
                "question_length": len(question),
            },
            trace_name="gaia_agent_run",
        )
        
        # LangGraph execution with Langfuse tracing
        result = self.graph.invoke({"messages": messages}, config=config)
        last_msg = result['messages'][-1].content.strip()

        match = re.search(r"FINAL ANSWER:\s*(.+)", last_msg, re.IGNORECASE)
        answer = match.group(1).strip() if match else last_msg.strip()

        return answer

def run_and_submit_all( profile: gr.OAuthProfile | None):
    """
    Fetches all questions, runs the BasicAgent on them, submits all answers,
    and displays the results.
    """
    # --- Determine HF Space Runtime URL and Repo URL ---
    space_id = os.getenv("SPACE_ID") # Get the SPACE_ID for sending link to the code

    if profile:
        username= f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # 1. Instantiate Agent ( modify this part to create your agent)
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None
    # In the case of an app running as a hugging Face space, this link points toward your codebase ( usefull for others so please keep it public)
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
             print("Fetched questions list is empty.")
             return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
         print(f"Error decoding JSON response from questions endpoint: {e}")
         print(f"Response text: {response.text[:500]}")
         return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run your Agent
    results_log = []
    answers_payload = []
    print(f"Running agent on {len(questions_data)} questions...")
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}")
            continue
        try:
            submitted_answer = agent(
                question_text,
                user_id=username,
                task_id=task_id,
                tags=["gaia", "evaluation", "batch"],
            )
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": submitted_answer})
        except Exception as e:
             print(f"Error running agent on task {task_id}: {e}")
             results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": f"AGENT ERROR: {e}"})

    if not answers_payload:
        print("Agent did not produce any answers to submit.")
        return "Agent did not produce any answers to submit.", pd.DataFrame(results_log)

    print("Answers Payload:", answers_payload)   

    # 4. Prepare Submission 
    submission_data = {"username": username.strip(), "agent_code": agent_code, "answers": answers_payload}
    status_update = f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'..."
    print(status_update)

    # 5. Submit
    print(f"Submitting {len(answers_payload)} answers to: {submit_url}")
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df


def test_single_question():
    """
    Fetches a single random question and runs the agent on it.
    This is useful for quick testing/debugging without running all questions.
    """
    api_url = DEFAULT_API_URL
    random_question_url = f"{api_url}/random-question"
    
    # 1. Instantiate Agent
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None
    
    # 2. Fetch a random question
    print(f"Fetching random question from: {random_question_url}")
    try:
        response = requests.get(random_question_url, timeout=15)
        response.raise_for_status()
        question_data = response.json()
        if not question_data:
            print("Fetched question is empty.")
            return "Fetched question is empty or invalid format.", None
        print(f"Fetched question: {question_data.get('task_id')}")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching question: {e}")
        return f"Error fetching question: {e}", None
    except requests.exceptions.JSONDecodeError as e:
        print(f"Error decoding JSON response: {e}")
        return f"Error decoding server response: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching question: {e}")
        return f"An unexpected error occurred: {e}", None
    
    # 3. Run the agent on the single question
    task_id = question_data.get("task_id")
    question_text = question_data.get("question")
    level = question_data.get("Level", "N/A")
    file_name = question_data.get("file_name", "")
    
    if not task_id or question_text is None:
        return "Invalid question format (missing task_id or question).", None
    
    results_log = []
    print(f"\n{'='*50}")
    print(f"Task ID: {task_id}")
    print(f"Level: {level}")
    print(f"File: {file_name if file_name else 'None'}")
    print(f"Question: {question_text[:200]}...")
    print(f"{'='*50}\n")
    
    try:
        print("Running agent...")
        submitted_answer = agent(
            question_text,
            user_id="test_user",
            task_id=task_id,
            tags=["gaia", "test", f"level_{level}"],
        )
        print(f"\nAgent Answer: {submitted_answer}")
        results_log.append({
            "Task ID": task_id,
            "Level": level,
            "File": file_name,
            "Question": question_text,
            "Agent Answer": submitted_answer
        })
        status = f"Test Complete!\n\nTask ID: {task_id}\nLevel: {level}\nFile: {file_name if file_name else 'None'}\n\nAnswer: {submitted_answer}"
    except Exception as e:
        print(f"Error running agent: {e}")
        results_log.append({
            "Task ID": task_id,
            "Level": level,
            "File": file_name,
            "Question": question_text,
            "Agent Answer": f"AGENT ERROR: {e}"
        })
        status = f"Test Failed!\n\nTask ID: {task_id}\nError: {e}"
    
    return status, pd.DataFrame(results_log)


# --- Build Gradio Interface using Blocks ---
with gr.Blocks() as demo:
    gr.Markdown("# Basic Agent Evaluation Runner")
    gr.Markdown(
        """
        **Instructions:**
        1.  Please clone this space, then modify the code to define your agent's logic, the tools, the necessary packages, etc ...
        2.  Log in to your Hugging Face account using the button below. This uses your HF username for submission.
        3.  **Test Single Question**: Click to fetch a random question and test your agent (no login required, no submission).
        4.  **Run Evaluation**: Click to fetch all questions, run your agent, submit answers, and see the score.
        ---
        **Disclaimers:**
        Once clicking on the "submit button, it can take quite some time ( this is the time for the agent to go through all the questions).
        This space provides a basic setup and is intentionally sub-optimal to encourage you to develop your own, more robust solution. For instance for the delay process of the submit button, a solution could be to cache the answers and submit in a seperate action or even to answer the questions in async.
        """
    )

    gr.LoginButton()

    with gr.Row():
        test_button = gr.Button("Test Single Random Question", variant="secondary")
        run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    # Removed max_rows=10 from DataFrame constructor
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    test_button.click(
        fn=test_single_question,
        outputs=[status_output, results_table]
    )
    
    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table]
    )

if __name__ == "__main__":
    print("\n" + "-"*30 + " App Starting " + "-"*30)
    
    # Initialize Langfuse + OpenTelemetry observability
    print("\n📊 Initializing Observability...")
    try:
        init_observability()
        verify_setup()
    except Exception as e:
        print(f"⚠️  Observability initialization failed: {e}")
        print("   Continuing without tracing (set LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY)")
    
    # Check for SPACE_HOST and SPACE_ID at startup for information
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID") # Get SPACE_ID at startup

    if space_host_startup:
        print(f"✅ SPACE_HOST found: {space_host_startup}")
        print(f"   Runtime URL should be: https://{space_host_startup}.hf.space")
    else:
        print("ℹ️  SPACE_HOST environment variable not found (running locally?).")

    if space_id_startup: # Print repo URLs if SPACE_ID is found
        print(f"✅ SPACE_ID found: {space_id_startup}")
        print(f"   Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(f"   Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main")
    else:
        print("ℹ️  SPACE_ID environment variable not found (running locally?). Repo URL cannot be determined.")

    print("-"*(60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for Basic Agent Evaluation...")
    try:
        demo.launch(debug=True, share=True)
    finally:
        # Ensure traces are flushed on shutdown
        shutdown_observability()