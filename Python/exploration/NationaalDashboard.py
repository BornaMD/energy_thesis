import requests

url = "https://api.ned.nl/v1/utilizations"

headers = {
 'X-AUTH-TOKEN': '020cf3519ca87e6dabd1ebba6d89df334e8793d6d764dd44ce0cd884b4c47d56',
 'accept': 'application/ld+json'}
params = {'point': 0, 'type': 2, 'granularity': 3, 'granularitytimezone': 1, 'classification': 2, 'activity': 1,
 'validfrom[strictly_before]': '2020-11-17', 'validfrom[after]': '2020-11-16'}
response = requests.get(url, headers=headers, params=params, allow_redirects=False)

print(response.text)

# save this as a csv file
with open('data.csv', 'w') as f:
    f.write(response.text)
    
