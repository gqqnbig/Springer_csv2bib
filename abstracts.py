import json
import math
import re
import sys
import time

import requests

try:
	import apiKeys
except ImportError:
	print('API keys are not loaded from file.')

import springer2json


def _normalizeDoi(doi):
	doi = doi.strip()
	doi = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:)', '', doi, flags=re.IGNORECASE)
	return doi.strip()


def _getDoi(paper):
	return _normalizeDoi(paper.get('DOI', ''))


def requestToSemanticScholar(dois, apiKey):
	if len(dois) > 500:
		print('Due to limits in SemanticScholar, only first 500 DOIs are checked.')
		print('Rerun the tool to load more.')
		dois = list(dois)[:200]

	response = requests.post('https://api.semanticscholar.org/graph/v1/paper/batch',
							 params={'fields': 'abstract,externalIds'},
							 json={'ids': ['DOI:' + doi for doi in dois]},
							 headers={'x-api-key': apiKey}
							 )
	return response


def getAbstractsBySemanticScholar(papers: list[dict]):
	todo = {p['DOI']: p for p in papers if p['DOI'] and not p.get('abstract', '')}
	if not todo:
		return
	print(f'Retrieve {len(todo)} abstracts.')

	key = apiKeys.semanticScholarKey
	while True:
		response = requestToSemanticScholar(set(todo.keys()), key)
		if response.status_code == 403 and key:
			print('Your API key is likely incorrect. Retry without API Key')
			key = ''
			continue

		if response.status_code == 429 and key:
			print('Too Many Requests with this key. Retry without API Key')
			key = ''
			continue

		if response.status_code != 200:
			print(response.text)
			return False
		break

	count = 0
	data = response.json()
	for responseItem in data:
		if responseItem is None:
			continue
		if responseItem.get('abstract', '') != '' and responseItem.get('externalIds', {}).get('DOI', '') != '':
			todo[responseItem['externalIds']['DOI']]['abstract'] = responseItem['abstract']
			count += 1

	print(f'{count} abstracts are retrieved.')


# def requestToSpringer(dois, apiKey):
# 	if len(dois) > 500:
# 		print('Due to limits in SemanticScholar, only first 500 DOIs are checked.')
# 		print('Rerun the tool to load more.')
# 		dois = list(dois)[:200]
#
# 	response = requests.post('https://api.semanticscholar.org/graph/v1/paper/batch',
# 							 params={'fields': 'abstract,externalIds'},
# 							 json={'ids': ['DOI:' + doi for doi in dois]},
# 							 headers={'x-api-key': apiKey}
# 							 )
# 	return response

def splitList(lst: list, groupSize) -> list[list]:
	"""
	Split a long list into groups with the specified group size.
	:param lst:
	:param groupSize:
	:return:
	"""
	groups = math.ceil(len(lst) / float(groupSize))
	groupSize = math.ceil(len(lst) / groups)

	return list(lst[i * groupSize:(i + 1) * groupSize] for i in range(groups))


def getAbstractsBySpringerApi(papers: list[dict]):
	todo = {p['DOI']: p for p in papers if p['DOI'] and not p.get('abstract', '') and p.get('URL', '').startswith('https://link.springer.com/')}
	if not todo:
		return False
	print(f'Going to retrieve {len(todo)} abstracts.')

	dois = list(set(todo.keys()))

	groups = splitList(dois, 25)

	success = 0
	for dois in groups:
		query = '(' + ' OR '.join(f'doi:"{d}"' for d in dois) + ')'

		response = requests.get('https://api.springernature.com/meta/v2/json?api_key=' + apiKeys.springerKey,
								params={'q': query,
										# Default Limit: By default, the API will return 10 results per request if no limit (p) is specified.
										# The maximum page size is 25 for Basic Plan.
										'p': 25})

		if response.status_code in [401, 403]:
			print('Your API key is likely incorrect.')
			return False
		if response.status_code == 414:
			print('You can\'t query so many DOIs. ' + requests.status_codes._codes[response.status_code][0])
			return False
		if response.status_code == 429:
			print('Too Many Requests with this key. Retry without API Key')
			return False

		if response.status_code != 200:
			print(response.text)
			return False

		data = response.json()

		print(data['result'])

		for responseItem in data['records']:
			doi = responseItem['doi']
			# Certain items may not have an abstract, such as the paper '38th European Congress of Pathology - Abstracts'
			if responseItem.get('abstract', ''):
				todo[doi]['abstract'] = responseItem['abstract']
				success += 1
			else:
				print('abstract is not found:')
				print(responseItem)

		time.sleep(1)

	print(f'{success} abstracts are retrieved.')
	return True


if __name__ == '__main__':
	inputFile = sys.argv[1]
	items = json.load(open(inputFile, 'r', encoding="utf-8"))
	for item in items:
		print(item['id'])
		item['title'] = springer2json.clean(item['title'])
		item['container-title'] = springer2json.clean(item['container-title'])
		if item.get('abstract', None) is None:
			item['abstract'] = ''
		else:
			item['abstract'] = springer2json.clean(item['abstract'])

		item['DOI'] = _getDoi(item)
	# getAbstractsBySemanticScholar(items)
	if getAbstractsBySpringerApi(items):
		outputFile = sys.argv[2]
		json.dump(items, open(outputFile, 'w', encoding="utf-8"), indent='\t')
