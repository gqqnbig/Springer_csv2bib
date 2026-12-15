import itertools
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import trees


def filterTerms(terms):
	# forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
	# 					 'that']
	forbiddenStartEnd = [r'\w{1,2}',  # stop words
						 'and', 'the', 'for',
						 'this', 'that', 'they',
						 'their', 'our', 'these',
						 'with', 'which', 'from',
						 'while', 'have']

	# exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	filtered = []
	for t in terms:
		# if re.search(exp1, t):
		# 	continue
		if re.search(exp2, t):
			continue
		filtered.append(t)
	return filtered


def loadCorpus(folder):
	"""
	:param folder:
	:return: list of terms, and a document-term matrix. A term is an unigram up to 3-gram.
	"""
	corpus = ngram.loadDocuments(pathlib.Path(folder))
	allDocs = [' '.join(v) for k, v in corpus.items()]

	# possible term: Game of 24
	vectorizer = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs)
	allTerms = vectorizer.get_feature_names_out().tolist()
	# print(f'Raw terms from vectorizer: {len(allTerms)}')

	# Filter unwanted terms, then rebuild matrix with clean vocabulary
	terms = filterTerms(allTerms)
	# print(f'Terms after filtering: {len(terms)}')

	keepIndices = [allTerms.index(t) for t in terms]
	tdm = tdm[:, keepIndices].toarray().astype(bool)

	return terms, tdm


def pickTermsTopRecall(poolSize: int, tdm):
	nDocs = tdm.shape[0]
	term_recall = tdm.sum(axis=0) / nDocs
	top_indices = np.argsort(term_recall, descending=True)[:poolSize]
	return top_indices


def buildQueryFromCorpora(positiveCorpora=[], negativeCorpora=[]):
	pass


if __name__ == '__main__':
	terms, tdm = loadCorpus(r'D:\systematic-mapping\corpora\seed')
	print(f'Term-document matrix: {tdm.shape}')

	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200
	termIndices = pickTermsTopRecall(poolSize, tdm)

	nDocs = tdm.shape[0]
	for i in termIndices[:20]:
		recall = tdm[:, i].sum() / nDocs
		print(f'{terms[i]!r} (recall={recall:.3f})')
