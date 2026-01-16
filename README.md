# Conversational RAG Agent

A Python-based conversational agent that answers questions grounded in a provided PDF document using Retrieval-Augmented Generation (RAG).

## Features
- **PDF Ingestion**: Extracts text and indexes it using ChromaDB.
- **Grounded Answers**: Uses OpenAI's GPT models to answer based *only* on the document.
- **Citations**: Provides exact page references (e.g., `[p22]`) for every claim.
- **Multi-turn Context**: Remembers previous questions in the session.
- **Zero Hallucination**: Returns "Not found in the document" if the answer isn't present.

## Setup

1. **Environment Setup**
    The project is designed to run in a virtual environment.
    ```bash
    # Ensure you are in the project root
    source venv/bin/activate  # On Mac/Linux
    ```

2. **Install Dependencies**
    ```bash
    pip install -r rag_agent/requirements.txt
    ```

3. **Configure API Key**
    Create a `.env` file in the root directory:
    ```ini
    OPENAI_API_KEY=sk-proj-your-key-here
    ```

## Usage

Run the agent by providing the path to a PDF file:

```bash
python rag_agent/main.py path/to/document.pdf
```

**Example:**
```bash
python rag_agent/main.py AEL_Earnings_Presentation_Q2-FY26.pdf
```

## Testing

Run the automated acceptance test suite to verify functionality:

```bash
python rag_agent/test_agent.py
```

## Example Interaction

Here is an example session based on `AEL_Earnings_Presentation_Q2-FY26.pdf`:

**User**: What is the consolidated total income in H1-26?
**Agent**: The consolidated total income in H1-26 is ₹44,281 crore [p22].

**User**: What is the CEO’s email address?
**Agent**: Not found in the document.

**User**: Summarize airport performance in H1-26.
**Agent**: In H1-26, Adani Airport Holdings Ltd (AAHL) saw growth in various aspects of airport performance:
- Passenger numbers increased at airports like Ahmedabad, Lucknow, Jaipur, Guwahati, Thiruvananthapuram, and Mumbai [p16][p32].
- Revenue from cargo increased by 14% year-on-year [p17].

**User**: Break that down into passenger and cargo changes.
**Agent**: In H1-26, there was an increase in passenger numbers... Ahmedabad airport saw an increase from 3.0 million passengers in Q2-25 to 3.1 million passengers in Q2-26 [p32]... Cargo volume at Ahmedabad airport increased from 0.3 lakh metric tons to 0.6 lakh metric tons [p32].
