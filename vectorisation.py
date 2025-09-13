import os
from sentence_transformers import SentenceTransformer, util
from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_path):
    """Extracts text from all pages of a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            text += txt + "\n"
    return text.strip()

def build_pdf_embeddings(pdf_path, model):
    """Extract text and create embeddings for each sentence/paragraph."""
    pdf_text = extract_text_from_pdf(pdf_path)

    # Split text into sentences/paragraphs
    input_texts = [line.strip() for line in pdf_text.split("\n") if line.strip()]

    # Prefix with "passage:" as per E5 model format
    passages = [f"passage: {txt}" for txt in input_texts]

    # Generate embeddings
    embeddings = model.encode(passages, normalize_embeddings=True)

    return input_texts, embeddings

def search(query, passages, passage_embeddings, model, top_k=3):
    """Perform semantic similarity search for a query against passages."""
    query_emb = model.encode([f"query: {query}"], normalize_embeddings=True)

    # Compute cosine similarity
    scores = util.cos_sim(query_emb, passage_embeddings)[0]

    # Get top-k results
    top_results = scores.topk(k=top_k)

    results = []
    for score, idx in zip(top_results[0], top_results[1]):
        results.append((passages[idx], float(score)))
    return results

if __name__ == "__main__":
    model = SentenceTransformer("intfloat/e5-small-v2")

    pdf_path = input("Enter path to PDF: ")
    passages, embeddings = build_pdf_embeddings(pdf_path, model)

    while True:
        query = input("\nEnter your query (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        results = search(query, passages, embeddings, model, top_k=3)
        print("\nTop matches:")
        for text, score in results:
            print(f"Score: {score:.4f} | Text: {text[:200]}...")
        
        print(embeddings)
        
