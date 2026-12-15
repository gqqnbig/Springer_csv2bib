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


def loadCorpus(folders):
	"""
	:param folders: list of folder paths
	:return: list of terms, document-term matrix, and list of doc counts per folder
	"""
	allDocs = []
	docCounts = []
	for folder in folders:
		corpus = ngram.loadDocuments(pathlib.Path(folder))
		allDocs.extend(' '.join(v) for v in corpus.values())
		docCounts.append(len(corpus))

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

	return terms, tdm, docCounts


def pickTermsTopRecall(poolSize: int, tdm):
	nDocs = tdm.shape[0]
	term_recall = tdm.sum(axis=0) / nDocs
	top_indices = np.argsort(term_recall, descending=True)[:poolSize]
	return top_indices


def buildQueryFromCorpora(poolSize, positiveCorpora=[], negativeCorpora=[]):
	"""
	Build a term-document matrix from all corpora, then rank terms by recall on positives.

	:param poolSize: number of top terms to return
	:param positiveCorpora: list of folder paths for positive documents
	:param negativeCorpora: list of folder paths for negative documents
	:return: terms, tdm, nPos, termIndices
	"""
	terms, tdm, docCounts = loadCorpus(positiveCorpora + negativeCorpora)
	nPos = sum(docCounts[:len(positiveCorpora)])

	if len(positiveCorpora) == 0:
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
	else:
		termIndices = pickTermsTopRecall(poolSize, tdm[:nPos])

	if len(negativeCorpora) == 0:
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 0. Precision calculation is skipped.')
	else:
		pass

	print(f'Term-document matrix: {tdm.shape} ({nPos} positive docs)')

	for i in termIndices[:20]:
		recall = tdm[:nPos, i].sum() / nPos
		print(f'  {terms[i]!r} (recall={recall:.3f})')


# return terms, tdm, nPos, termIndices


if __name__ == '__main__':
	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200

	buildQueryFromCorpora(
		poolSize,
		positiveCorpora=[r'D:\systematic-mapping\corpora\seed'],
		negativeCorpora=[],
	)
