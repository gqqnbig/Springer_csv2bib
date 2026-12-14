import itertools
import math
import pathlib

import ngram
import trees

if __name__ == '__main__':
	targetFolder = pathlib.Path(r'D:\systematic-mapping\corpora\Not contain Puzzle')
	corpus = ngram.loadDocuments(targetFolder)

	forbiddenWords = {'large', 'language', 'model', 'llm', 'llms'}
	ngrams = list()
	for n in range(1, 5):
		for g in ngram.generateNGrams(corpus.values(), n):
			if len(set(g).intersection(forbiddenWords)) > 0:
				continue

			ngrams.append(' '.join(g))

	n = len(ngrams)
	print(f'Total n-grams: {n}')
	total = sum(math.comb(n, k) for k in range(1, 8))
	print(f'Naive total queries (up to 7 terms): {total:.4e}')

	spanCorpus = {k: ' '.join(v) for k, v in corpus.items()}
	for term in ngrams:
		t = trees.QueryTree('OR', [term])
		hits = t.search(spanCorpus)
		print(f'{term!r} covers {len(hits)} files.')
	exit(0)

	t = trees.QueryTree('OR', ['large language model'])
	hits = t.search(spanCorpus)
	print(hits)

	# searchTermCombinations= len( itertools.combinations(ngrams, 2))

	count = 0
	for searchTerms in itertools.combinations(ngrams, 7):
		for t in trees.enumerateDisjunctiveNormalForms(searchTerms):
			count += 1
	# hits = t.search(spanCorpus)
	# if len(hits) > 13:
	# 	print(t)
	# 	print(f'Hits: {len(hits)}')
	print(count)
