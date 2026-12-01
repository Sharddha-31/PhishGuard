from urllib.parse import urlsplit
import tldextract
import ipaddress

def feature_extraction(userInput):
    # Total URL length
    urlLen = len(userInput)

    # Number of digits in the URL
    totalDigits = sum(c.isdigit() for c in userInput)

    # Total number of hyphens
    totalHyphen = 0
    for c in userInput:
        if c == "-":
            totalHyphen += 1

    # Total number of dots
    totalDots = 0
    for c in userInput:
        if c == ".":
            totalDots += 1

    # Extract URL components
    URL = urlsplit(userInput)
    URLdefined = tldextract.extract(userInput)

    hostName = URL.hostname

    # Check whether URL uses HTTPS
    usesHTTPS = URL.scheme == "https"

    # Check whether suspicious keywords appear
    totalSusWord = 0

    suspiciousKeywords = [
        "login", "verify", "secure", "account",
        "update", "password", "confirm", "bank",
        "urgent", "reward", "free"
    ]

    for word in suspiciousKeywords:
        if word in userInput.lower():
            totalSusWord += 1

    # Check whether hostname is an IP address
    try:
        ipaddress.ip_address(hostName)
        isIp = True
    except ValueError:
        isIp = False

    # Count the number of subdomains
    numSubdomains = 0

    if not isIp and URLdefined.subdomain != "":
        numSubdomains = len(URLdefined.subdomain.split("."))

    # All the features combined
    features = {
        "url_length": urlLen,
        "domain_name": hostName,
        "protocol": URL.scheme,
        "num_digits": totalDigits,
        "num_hyphens": totalHyphen,
        "num_dots": totalDots,
        "num_subdomains": numSubdomains,
        "uses_https": usesHTTPS,
        "num_suspicious_keywords": totalSusWord,
        "is_ip_address": isIp
    } 
    return features

if __name__ == "__main__":
    userInput = input("Enter a URL: ")
    results = feature_extraction(userInput)

    for key, value in results.items():
        print(key, ":", value)