from scrapingbee import ScrapingBeeClient

client = ScrapingBeeClient(api_key='0P842RXJX9MH44GKIBALINEAWADUGQ00DN7HXAHI0OV17V6RD2V8056KAUPZDJVHBXP7R36QUA9FMZQ2')

response = client.get("https://adidas.co.in/")

print('Response HTTP Status Code: ', response.status_code)
print('Response HTTP Response Body: ', response.content)