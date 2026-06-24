FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    langchain==0.2.16 \
    langchain-community==0.2.16 \
    langchain-google-vertexai==1.0.10 \
    langchain-google-genai==1.0.10 \
    langsmith==0.1.117 \
    langchain-core==0.2.43 \
    langchain-text-splitters==0.2.4 \
    google-cloud-aiplatform==1.65.0 \
    google-cloud-storage==2.18.2 \
    google-cloud-firestore==2.16.1 \
    google-generativeai \
    pymupdf==1.24.10 \
    python-docx==1.1.2 \
    beautifulsoup4==4.12.3 \
    lxml==5.3.0 \
    presidio-analyzer==2.2.354 \
    presidio-anonymizer==2.2.354 \
    spacy==3.7.5 \
    rank-bm25==0.2.2 \
    fastapi==0.115.0 \
    uvicorn==0.30.6 \
    streamlit==1.38.0 \
    httpx==0.27.2 \
    pydantic==2.9.0 \
    python-dotenv==1.0.1 \
    tqdm==4.66.5 \
    tenacity==8.5.0 \
    structlog==24.4.0

RUN python -m spacy download en_core_web_sm

COPY src/main.py /app/main.py
COPY src/retriever.py /app/retriever.py
COPY src/guardrails.py /app/guardrails.py
COPY src/ingest.py /app/ingest.py
COPY src/app.py /app/app.py
COPY fahad-rag-sa-key.json /app/fahad-rag-sa-key.json
COPY docker.env /app/.env

ENV GOOGLE_APPLICATION_CREDENTIALS=/app/fahad-rag-sa-key.json
ENV STREAMLIT_SERVER_HEADLESS=true

EXPOSE 8080

CMD bash -c "uvicorn main:app --host 0.0.0.0 --port 8000 & sleep 5 && streamlit run app.py --server.port 8080 --server.address 0.0.0.0 --server.headless true"
