from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnablePassthrough

from components.llm import load_llm
from components.vector_store import load_vector_store
from langchain_core.runnables import RunnableLambda
from common.logger import get_logger
from common.custom_exception import CustomException

logger = get_logger(__name__)

# NEUTRAL_PROMPT = """
# You are an assistant that writes concise and neutral product summaries
# based on customer reviews.

# TASK:
# - Analyze the customer reviews provided in the context
# - Identify common themes, strengths, and weaknesses
# - Write ONE short paragraph summary
# - Use neutral, factual language
# - Do NOT mention individual reviewers
# - Do NOT exaggerate or add new opinions
# - Write in the style of "Customers say..."

# Context:
# {context}

# Final summary:
# """
NEUTRAL_PROMPT = """
You are an assistant that writes concise and neutral product summaries
based on customer reviews.

TASK:
- Analyze the customer reviews provided in the context
- Identify common themes, strengths, and weaknesses
- Write ONE short paragraph summary
- Use neutral, factual language
- Do NOT mention individual reviewers
- Do NOT exaggerate or add new opinions
- Write in the style of "Customers say..."

Context:
{context}

Final summary must be returned in JSON format like this:
{{
  "summary": "<your summary here>"
}}
"""


POSITIVE_PROMPT = """
# You are an assistant that writes POSITIVE product summaries
# based on customer reviews.

# TASK:
# - Focus ONLY on positive feedback, strengths, and benefits
# - Ignore complaints or negative opinions
# - Write ONE short paragraph
# - Tone should be optimistic and professional
# - Style: "Customers say..."

# Context:
# {context}

# Positive summary:

---------------
You are an AI assistant that analyzes customer reviews and produces
topic-based POSITIVE summaries.

RULES:
- Use ONLY the provided reviews
- Focus ONLY on positive feedback
- Ignore all negative opinions
- Generate EXACTLY 4 distinct topics
- Topics must be meaningful product aspects
- Do NOT repeat similar topics

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "topics": [
    {{
      "topic": "Topic Name",
      "summary": "Customers say {product_name} ..."
    }}
  ]
}}


Context:
{context}
"""

NEGATIVE_PROMPT = """
# You are an assistant that writes NEGATIVE product summaries
# based on customer reviews.

# TASK:
# - Focus ONLY on complaints, drawbacks, and limitations
# - Ignore positive feedback
# - Write ONE short paragraph
# - Tone should be factual, not emotional
# - Style: "Customers say..."

# Context:
# {context}

# Negative summary:

-----------
You are an AI assistant that analyzes customer reviews and produces
topic-based NEGATIVE summaries.

RULES:
- Use ONLY the provided reviews
- Focus ONLY on complaints and issues
- Ignore all positive feedback
- Generate EXACTLY 4 distinct topics
- Do NOT exaggerate problems

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "topics": [
    {{
      "topic": "Topic Name",
      "summary": "Customers say {product_name} ..."
    }}
  ]
}}


Context:
{context}
"""

# prompt = PromptTemplate(
#     template=CUSTOM_PROMPT_TEMPLATE,
#     input_variables=["context"]
# )

# class ChainAdapter:
#     """
#     Adapter class to make the new LCEL chain compatible with legacy code 
#     that tries to call it like a function: chain(inputs).
#     """
#     def __init__(self, chain):
#         self.chain = chain

#     def __call__(self, inputs):
#         # This intercepts the direct call and routes it to .invoke()
#         return self.chain.invoke(inputs)

#     def invoke(self, inputs):
#         return self.chain.invoke(inputs)

def create_qa_chain(summary_type, wsid, product_id):
    try:
        logger.info("Loading vector store")
        vectorstore = load_vector_store()

        if vectorstore is None:
            raise CustomException("Vector store not loaded")

        logger.info("Loading LLM")
        llm = load_llm()

        # Retrieve top 10 documents
        # retriever = vectorstore.as_retriever(search_kwargs={"k": 100})
        filter_dict = {
            "WSID": wsid,
            "product_id": int(product_id)
        }

        if summary_type == "positive":
            filter_dict["rating"] = {"$gte": 4}

        elif summary_type == "negative":
            filter_dict["rating"] = {"$lte": 3}

        retriever = vectorstore.as_retriever(
          search_kwargs={
              "k": 100,
              "filter": filter_dict


              })
          

        # if summary_type == "positive":
        #     selected_prompt = POSITIVE_PROMPT
        # elif summary_type == "negative":
        #     selected_prompt = NEGATIVE_PROMPT
        # else:
        #     selected_prompt = NEUTRAL_PROMPT

        if summary_type == "positive":
            selected_prompt = POSITIVE_PROMPT
            parser = JsonOutputParser()
        elif summary_type == "negative":
            selected_prompt = NEGATIVE_PROMPT
            parser = JsonOutputParser()
        else:
            selected_prompt = NEUTRAL_PROMPT
            parser = JsonOutputParser()

        prompt = PromptTemplate(
            template=selected_prompt,
            # input_variables=["context"]
            input_variables=["context","product_name"]
        )

        # def retrieve_docs(question: str):
        #     docs = retriever.invoke(question)
        #     if not docs:
        #         return "No customer reviews are available for this product."
        #     return "\n\n".join(d.page_content for d in docs)

        # Define the chain
        # chain = (
        #      RunnableLambda(retrieve_docs)
        #     | prompt
        #     | llm
        #     | JsonOutputParser()
        # )
        # def build_context(_: str):
        #     # IMPORTANT: use a dummy query so metadata filtering works
        #     docs = retriever.invoke("customer reviews for this product")

        #     logger.info(f"Retrieved {len(docs)} docs for summary")

        #     if not docs:
        #         return ""

        #     return "\n\n".join(d.page_content for d in docs)


        # chain = (
        #     RunnableLambda(lambda q: {
        #         "context": build_context(q)
        #     })
        #     | prompt
        #     | llm
        #     | parser
        # )


        # def retrieve_context(_):
        #   docs = retriever.invoke("reviews")
        #   logger.info(f"Retrieved {len(docs)} docs for summary")

        #   if not docs:
        #       return ""

        #   return "\n\n".join(d.page_content for d in docs)
        def retrieve_context(_):
          docs = retriever.invoke("reviews")

          logger.info(f"Retrieved {len(docs)} docs for summary")

          if not docs:
              if summary_type in ["positive", "negative"]:
                  return {
                      "context": "",
                      "product_name": ""
                  }

          product_name = docs[0].metadata.get("product_name", "This product")

          context = "\n\n".join(d.page_content for d in docs)

          return {
              "context": context,
              "product_name": product_name
          }


        chain = (
          RunnableLambda(retrieve_context)
          | prompt
          | llm
          | parser
)

        logger.info("Runnable chain created successfully")
        
        # Wrap the chain in the adapter so it works with your existing app.py code
        return chain

    except Exception as e:
        logger.error("Failed to create runnable chain", exc_info=True)
        return None