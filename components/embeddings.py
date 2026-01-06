from langchain_community.embeddings import HuggingFaceEmbeddings
from common.logger import get_logger
from common.custom_exception import CustomException
from config.config import EMBEDDING_MODEL_NAME
from dotenv import load_dotenv
load_dotenv()
logger = get_logger(__name__)

def get_embedding_model():
    try:
        logger.info("Initializing our embedding model")
        model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME,
                                      model_kwargs = {'device':'cpu'})
        logger.info("Huggingface embeddding model loaded successfully")
        return model
    except Exception as e:
        error_message = CustomException("Error occured while loading embedding model")
        logger.error(error_message)
        raise error_message