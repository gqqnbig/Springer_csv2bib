import json
import re
import sys
import pathlib

import spacy
import spacy.tokens
import numerizer

def getLemma(token: spacy.tokens.Token):
	if token.lemma_.lower() == 'puzzles':
		return 'puzzle'
	if token.lemma_.lower() == 'solving':
		return 'solve'
	if token.lemma_.lower() == 'generation':
		return 'generate'
	return token.lemma_


def cleanAbstract(text: str):
	# remove thousands separators
	text = re.sub(r'(\d),(\d\d\d)\b', r'\1\2', text)
	text = re.sub(r'<sup>.+?</sup>', ' ', text)
	text = re.sub(r'New York Times', 'NYT', text)
	text = re.sub(r'large language models?', 'LLM', text, flags=re.IGNORECASE)
	text = re.sub(r'\bllms\b', 'LLM', text, flags=re.IGNORECASE)

	matches = list(re.finditer('all rights reserved', text, flags=re.IGNORECASE))
	if matches:
		text = text[:matches[-1].start()] + text[matches[-1].end():]

	p = text.rfind('\xA9', -200)
	if p != -1:
		text = text[:p]
	# Normalize numerical words to numeric strings.
	return text


if __name__ == '__main__':
	inputFile = sys.argv[-1]

	with open(inputFile, 'r', encoding="utf-8") as f:
		entries = json.load(f)

	try:
		p = sys.argv.index('-o')
		outputFolder = pathlib.Path(sys.argv[p + 1])
		if outputFolder.is_file():
			print(f'{outputFolder} is a regular file. I can\'t change it to a folder.', file=sys.stderr)
			exit(1)
		outputFolder.mkdir(parents=True, exist_ok=True)
	except:
		path = pathlib.Path(inputFile)
		outputFolder = path.parent
		outputFolder /= path.stem
		outputFolder.mkdir(parents=False, exist_ok=True)

	nlp = spacy.load("en_core_web_md")
	for entry in entries:
		file_path = outputFolder / (entry["id"] + '.txt')
		with open(file_path, "w", encoding="utf-8") as f:
			if 'abstract' not in entry:
				print(f'{entry["title"]} doesn\'t have abstract')
				entry["abstract"] = ''
			content = cleanAbstract(entry["title"]) + "\n\n" + entry["abstract"]
			content = numerizer.numerize(content)
			content = cleanAbstract(content)
			doc = nlp(content)
			s = ' '.join([getLemma(token) for token in doc])

			f.write(s)

	print(f"Created {len(entries)} files in {outputFolder}")
