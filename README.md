# Sentiment Analysis and Clustering of Articles

This problem solving challenge analyses articles from NASA and Volkswagen datasets to extract meaningful insights through sentiment analysis, clustering, and reporting. It also identifies and saves articles with positive and negative sentiment values to CSV files.

## Features
1. **Data Preprocessing**:
   - Reads and cleans JSONL files containing article data.
   - Combines title and content into a single text field for analysis.

2. **Feature Extraction**:
   - Performs TF-IDF vectorization to represent textual data.
   - Conducts sentiment analysis using TextBlob to assign polarity scores to each article.
   - Counts the number of articles from each source.

3. **Clustering**:
   - Applies KMeans clustering to group articles into clusters based on their textual content.
   - Identifies key terms, sentiment distribution, and dominant sources for each cluster.

4. **Reports**:
   - Provides an overview of the dataset, including total articles, unique sources, and sentiment distribution.
   - Highlights cluster-level insights, such as size, average sentiment, and key terms.

5. **Extreme Sentiment Articles**:
   - Identifies and saves articles with the most positive and most negative sentiment from each dataset to CSV files.

## Files
- `nasa_top_articles.csv`: Contains articles with the highest and lowest sentiment from the NASA dataset.
- `volkswagen_top_articles.csv`: Contains articles with the highest and lowest sentiment from the Volkswagen dataset.

## Installation

First check if Poetry is installed on your machine, run:

```shell
poetry --version
```

If poetry is not installed you can follow the instructions provided in the [Poetry documentation](https://python-poetry.org/docs/#:~:text=macOS%20and%20Windows.-,Installation,-If%20you%20are)

After this run: 

install all the necessary dependencies


