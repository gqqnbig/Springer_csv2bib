import os
import re
import sys
from pathlib import Path


def loadDocuments(folder: Path) -> dict[str, list[str]]:
	documents = dict()
	for file in os.listdir(folder):
		f = folder / file
		if f.is_dir():
			continue
		text = f.read_text(encoding="utf-8")
		text = text.lower()
		document = re.findall(r'\w+', text)
		documents[str(f)] = document

	return documents


def generateNGrams(documents, gramSize) -> set:
	assert gramSize > 0
	ngrams = set()
	for document in documents:
		ngramsDoc = [tuple(document[i: i + gramSize]) for i in range(len(document) - gramSize + 1)]
		ngrams.update(ngramsDoc)
	return ngrams


if __name__ == "__main__":
	try:
		p = sys.argv.index('-n')
		gramSize = int(sys.argv[p + 1])
	except:
		print('A number must be supplied for the -n option.', file=sys.stderr)
		exit(1)

	folder = Path(sys.argv[-1])
	if not folder.is_dir():
		print(f"Error: '{folder}' is not a directory", file=sys.stderr)
		sys.exit(1)

	documents = loadDocuments(folder)
	ngrams = list()
	for n in range(1, 5):
		ngrams.extend(generateNGrams(documents, n))
	print(len(ngrams))

# counter = Counter()
# file_sets = {}
# for file in os.listdir(folder):
# 	f = folder / file
# 	if f.is_dir():
# 		continue
# 	text = f.read_text(encoding="utf-8")
# 	words = re.findall(r'\w+', text)
# 	counter.update(ngrams)
# 	for ng in set(ngrams):
# 		file_sets[ng] = file_sets.get(ng, 0) + 1
#
# for ngram, count in counter.most_common():
# 	print(f"{count}\t{file_sets[ngram]}\t{' '.join(ngram)}")
