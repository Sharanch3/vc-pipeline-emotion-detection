import os
import pandas as pd
import spacy
import logging


def logger_setup(name, log_file, level= logging.DEBUG):

    logger  = logging.getLogger(name = name)
    logger.setLevel(level)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger


logger = logger_setup(name='data_preprocessing', log_file='./logs/data_preprocessing.log')



def load_csv_safe(path: str) -> pd.DataFrame:
    try:
        logger.info(f"Reading CSV: {path}")
        df = pd.read_csv(path)
        if df.empty:
            logger.error(f"ERROR: File is empty — {path}")
            raise ValueError("CSV file is empty.")
        logger.info(f"Successfully loaded: Shape = {df.shape}")
        return df

    except FileNotFoundError:
        logger.exception(f"File not found: {path}")
        raise
    except pd.errors.EmptyDataError:
        logger.exception(f"No columns/data found in CSV: {path}")
        raise
    except Exception as e:
        logger.exception(f"Error loading CSV {path}: {e}")
        raise


def lower_replace(series):
    try:
        logger.debug("Starting lower_replace() processing...")
        series = series.fillna("").astype(str)

        output = series.str.lower()
        output = output.str.replace(r'\[.*?\]', '', regex=True)
        output = output.str.replace(r'[^\w\s]', '', regex=True)
        output = output.str.replace(r'https?://\S+|www\.\S+', '', regex=True)
        
        logger.debug("Completed lower_replace()")
        return output
    
    except Exception as e:
        logger.exception(f"Error in lower_replace: {e}")
        raise


def token_lemma_nonstop_pipe(texts):
    outputs = []
    try:
        logger.debug("Running spaCy pipeline...")
        for doc in nlp.pipe(texts, disable=["ner", "parser"]):
            outputs.append(' '.join([token.lemma_ for token in doc if not token.is_stop]))
        logger.debug("Completed token_lemma_nonstop_pipe()")
        return outputs

    except Exception as e:
        logger.exception(f"Error in token_lemma_nonstop_pipe: {e}")
        raise


def nlp_pipeline(series):
    try:
        logger.info("Starting NLP preprocessing on text...")
        output = lower_replace(series)
        output = token_lemma_nonstop_pipe(output)
        logger.info("Completed NLP preprocessing.")
        return output
    except Exception as e:
        logger.exception(f"Error in NLP pipeline: {e}")
        raise


def main():
    try:
        # Load spaCy
        logger.info("Loading spaCy model...")
        global nlp
        nlp = spacy.load('en_core_web_sm')
        logger.info("spaCy model loaded.")

        # Load input data
        train_data = load_csv_safe('./data/raw/train.csv')
        test_data = load_csv_safe('./data/raw/test.csv')

        # Check column existence
        if "sentiment" not in train_data.columns or "sentiment" not in test_data.columns:
            raise KeyError("'sentiment' column not found in CSV files")

        # Apply preprocessing
        train_data["sentiment"] = nlp_pipeline(train_data["sentiment"])
        test_data["sentiment"] = nlp_pipeline(test_data["sentiment"])

        # Save data
        data_path = os.path.join("data", "interim")
        logger.info(f"Creating directory (if not exists): {data_path}")
        os.makedirs(data_path, exist_ok=True)

        train_path   = os.path.join(data_path, "train_processed.csv")
        test_path    = os.path.join(data_path, "test_processed.csv")

        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)

        logger.info(f"Saved processed training data: {train_path}")
        logger.info(f"Saved processed testing data: {test_path}")

        logger.info("Data preprocessing completed successfully!")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()


