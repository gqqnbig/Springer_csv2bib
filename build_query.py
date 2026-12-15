import pathlib

import ngram

def getPossibleTerms(documents):
	# forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
	# 					 'that']
	# forbiddenStartEnd = [r'\w{1,3}',  # stop words
	# 					 ]

	# exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	# exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	ngrams = list()
	for n in range(1, 5):
		for g in ngram.generateNGrams(documents, n):
			t = ' '.join(g)
			# if re.search(exp1, t) or re.search(exp2, t):
			# 	continue

			ngrams.append(t)
	return ngrams



if __name__ == '__main__':
	corpus=ngram.loadDocuments(pathlib.Path(r'D:\systematic-mapping\corpora\seed'))
