# Latin Vocabulary Generator

A standalone tool for generating Latin vocabulary lists from ancient poems using various online sources (**Wiktionary** and **Whitaker's Words**).

This tool is designed to help scholars and students quickly create vocabulary lists for Latin texts, filter out common "core" words (based on the Dickinson Core 1000 list), and provide structured, accurate morphological analysis.

## Features

- **Dual Lexicon Support**: Choose between scraping Wiktionary or using Whitaker's Words (via latin-words.com).
- **Core Word Filtering**: Automatically skips common words based on the Dickinson Core 1000 list.
- **Advanced Morphology**: Includes a rule-based morphological analyzer to disambiguate forms and predict parts of speech.
- **Parallel Processing**: Whitaker's scraper supports parallel lookups for speed.
- **Macron Support**: Preserves macrons while allowing for stripped-macron lookups.
- **Clean JSON Output**: Generates structured JSON files suitable for use in educational apps or digital editions.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/latin-vocab-gen.git
cd latin-vocab-gen

# Install the package
pip install .

# Or install dependencies manually
pip install requests beautifulsoup4
```

## Usage

### Using Wiktionary (Scraper)

```bash
latin-vocab-wiktionary poem.txt core_vocab.csv output.json
```

- `poem.txt`: A text file with one poetic line per line.
- `core_vocab.csv`: The Dickinson Core 1000 list (included in `src/latin_vocab/data/`).
- `output.json`: The generated vocabulary file.

### Using Whitaker's Words (Online Interface)

```bash
latin-vocab-whitaker poem.txt core_vocab.csv output.json
```

## Project Structure

- `src/latin_vocab/`: Core Python package.
  - `wiktionary.py`: Scraper for Wiktionary definitions.
  - `whitaker.py`: Scraper for latin-words.com (Whitaker's Words).
  - `morphology.py`: Advanced morphological analysis logic.
- `src/latin_vocab/data/`: Includes `core_vocab.csv`.

## Core Vocab List
This project uses the **Dickinson College Core 1000** list for filtering common Latin words. 
See [Dickinson Core Vocab](http://dcc.dickinson.edu/vocab/core-vocabulary) for more information.

## License

This project is licensed under the **MIT License**. See `LICENSE` for details.

## Acknowledgments

- **Wiktionary** (https://en.wiktionary.org/)
- **Whitaker's Words** (William Whitaker, online at https://latin-words.com/)
- **Dickinson College Commentaries** (http://dcc.dickinson.edu/)
