import os
import chromadb
from openai import OpenAI
import uuid
import json
from dotenv import load_dotenv, find_dotenv
from unstructured.staging.base import elements_from_dicts
from unstructured.chunking.title import chunk_by_title

load_dotenv(find_dotenv(), override=True)

def table_summarizer(table_text_as_html:str):
    """
    Summarizes a table given its HTML representation.
    """

    client = OpenAI()

    prompt = f"""
    You are a helpful assistant that summarizes tables. 
    Given the following table in HTML format, provide a concise summary of the table's content. 
    Write 2–4 sentences saying what the table reports: topic, periods, units, and the row and column labels, copied exactly as written. Don't list many numbers and don't add anything that isn't in the table.  
    Provide your summary in clear and concise language.

    Table HTML:
    {table_text_as_html}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=300
    )

    summary = response.choices[0].message.content.strip()
    
    return summary

def dicts_to_elements_chunks(list_of_dict):
    """
    Converts a list of dictionaries to Unstructured elements and then chunks them by title.
    """

    elements = elements_from_dicts(list_of_dict)
    cleaned_elements_chunk = chunk_by_title(
        elements,
        multipage_sections = True,
        combine_text_under_n_chars = 500,
        max_characters = 1500
    )

    return cleaned_elements_chunk


def push_parent_child_raw(cleaned_elements_chunk):
    """
    Splits semantic chunks into sentence-level children, embeds the children, 
    and links them back to the full parent text.
    """
    
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    child_collection =  chroma_client.get_or_create_collection("Child_Collection")

    open_ai = OpenAI()

    parent_store = {}

    c_ids = []
    c_documents = []
    c_metadatas = []
    c_embeddings = []

    for chunk in cleaned_elements_chunk:
        chunk = chunk.to_dict()
        parent_id = str(uuid.uuid4())

        if chunk["type"] in ("Table", "TableChunk"):
            parent_text = chunk["metadata"]["text_as_html"] or ""
            child_sentences = table_summarizer(parent_text).split(". ")
            parent_store[parent_id] = {
                "type": "Table",
                "text" : parent_text,
                "page_number" : chunk["metadata"]["page_number"] or 0,
                "file_name" : chunk["metadata"]["filename"] or "unknown"
            }
        
        else:
            parent_text = chunk["text"]
            child_sentences = parent_text.split(". ")

            parent_store[parent_id] = {
                "type": "Text",
                "text" : parent_text,
                "page_number" : chunk["metadata"]["page_number"] or 0,
                "file_name" : chunk["metadata"]["filename"] or "unknown"
            }

        for sentence in child_sentences:
            clean_sentence = sentence.strip()

            if len(clean_sentence) < 15:
                continue

            response = open_ai.embeddings.create(
                input=clean_sentence,
                model="text-embedding-3-small"
            )

            c_ids.append(str(uuid.uuid4()))
            c_documents.append(clean_sentence)
            c_metadatas.append({"parent_id" : parent_id})
            c_embeddings.append(response.data[0].embedding)

    child_collection.add(
        ids=c_ids,
        documents=c_documents,
        metadatas=c_metadatas,
        embeddings=c_embeddings
    )

    with open ("parent_store.json", "w") as f:
        json.dump(parent_store, f, indent=4)

    return child_collection