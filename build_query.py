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


def pickTermsTopPrecision(poolSize: int, tdmPos, tdmNeg):
	pos_hits = tdmPos.sum(axis=0)
	neg_hits = tdmNeg.sum(axis=0)
	total_hits = pos_hits + neg_hits
	precision = np.divide(pos_hits, total_hits, out=np.zeros(len(pos_hits), dtype=float), where=total_hits > 0)
	top_indices = np.argsort(precision, descending=True)[:poolSize]
	return top_indices


def greedyBuild(tdm, nPos: int, bestRecallTermIndices, bestPrecisionTermIndices, terms):
	top = 20
	nNeg = tdm.shape[0] - nPos
	pos_hits = tdm[:nPos].sum(axis=0) if nPos > 0 else np.zeros(tdm.shape[1])
	neg_hits = tdm[nPos:].sum(axis=0) if nNeg > 0 else np.zeros(tdm.shape[1])

	seen = set()
	indices = list(bestRecallTermIndices[:top]) + list(bestPrecisionTermIndices[:top])
	for i in indices:
		if i in seen:
			continue
		seen.add(i)

		parts = [f'{terms[i]!r}']
		recall = pos_hits[i] / nPos if nPos > 0 else 0
		parts.append(f'recall={recall:.3f}')
		total = pos_hits[i] + neg_hits[i]
		prec = pos_hits[i] / total if total > 0 else 0
		parts.append(f'precision={prec:.3f}')
		# parts.append(f'pos={pos_hits[i]}')
		# parts.append(f'neg={neg_hits[i]}')
		print(", ".join(parts))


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
	print(f'Term-document matrix: {tdm.shape} ({nPos} positive, {tdm.shape[0] - nPos} negative docs)')

	if positiveCorpora:
		# Rank terms by recall on positive documents
		bestRecallTermIndices = pickTermsTopRecall(poolSize, tdm[:nPos])
	else:
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
		bestRecallTermIndices = []

	if negativeCorpora:
		# Rank terms by precision (high positive hit rate, low negative hit rate)
		bestPrecisionTermIndices = pickTermsTopPrecision(poolSize, tdm[:nPos], tdm[nPos:])
	else:
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')
		bestPrecisionTermIndices = []

	greedyBuild(tdm, nPos, bestRecallTermIndices, bestPrecisionTermIndices, terms)


if __name__ == '__main__':
	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200

	buildQueryFromCorpora(
		poolSize,
		positiveCorpora=[r'D:\systematic-mapping\corpora\Contain Puzzle', r'D:\systematic-mapping\corpora\Not contain Puzzle'],
		negativeCorpora=[],
	)
