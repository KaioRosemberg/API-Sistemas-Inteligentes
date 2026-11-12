import socket
from ipaddress import IPv6Address, ip_address, ip_network
from urllib.parse import urljoin, urlsplit

from urllib3 import HTTPConnectionPool, HTTPSConnectionPool, Timeout
from urllib3.exceptions import HTTPError


IPV6_UNICAST_GLOBAL = ip_network("2000::/3")
STATUS_REDIRECIONAMENTO = {301, 302, 303, 307, 308}
LIMITE_REDIRECIONAMENTOS = 5


def _ip_publico(endereco: str) -> bool:
    ip = ip_address(endereco)
    if isinstance(ip, IPv6Address):
        if ip.ipv4_mapped is not None:
            return _ip_publico(str(ip.ipv4_mapped))
        if ip not in IPV6_UNICAST_GLOBAL or ip.sixtofour is not None:
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _baixar_uma_url(fonte: str, limite_bytes: int) -> bytes | str:
    destino = urlsplit(fonte)
    if (
        destino.scheme not in {"http", "https"}
        or not destino.hostname
        or destino.username is not None
    ):
        raise ValueError("Use uma URL pública HTTP ou HTTPS.")

    hostname = destino.hostname.encode("idna").decode("ascii").rstrip(".")
    https = destino.scheme == "https"
    porta_padrao = 443 if https else 80
    porta = destino.port if destino.port is not None else porta_padrao
    if porta == 0:
        raise ValueError("A porta da URL é inválida.")

    respostas_dns = socket.getaddrinfo(hostname, porta, type=socket.SOCK_STREAM)
    ips_dns = (endereco[4][0] for endereco in respostas_dns)
    ips = list(dict.fromkeys(ip for ip in ips_dns if _ip_publico(ip)))
    if not ips:
        raise ValueError("A URL precisa apontar para um endereço público.")

    host = f"[{hostname}]" if ":" in hostname else hostname
    if porta != porta_padrao:
        host = f"{host}:{porta}"
    caminho = destino.path or "/"
    if destino.query:
        caminho = f"{caminho}?{destino.query}"

    ultimo_erro = None
    for ip in ips[:3]:
        # Conecta ao IP que foi validado e verifica o certificado pelo nome da URL.
        timeout = Timeout(connect=5, read=10)
        if https:
            pool = HTTPSConnectionPool(ip, porta, timeout=timeout, server_hostname=hostname)
        else:
            pool = HTTPConnectionPool(ip, porta, timeout=timeout)

        try:
            with pool, pool.urlopen(
                "GET",
                caminho,
                headers={"Host": host, "Accept-Encoding": "identity"},
                redirect=False,
                retries=False,
                preload_content=False,
                assert_same_host=False,
            ) as resposta:
                if resposta.status in STATUS_REDIRECIONAMENTO:
                    local = resposta.headers.get("Location")
                    if not local:
                        raise ValueError("A URL retornou um redirecionamento sem destino.")
                    return urljoin(fonte, local)
                if not 200 <= resposta.status < 300:
                    raise ValueError("A URL respondeu com erro.")
                return resposta.read(limite_bytes + 1, decode_content=False)
        except (HTTPError, OSError) as erro:
            ultimo_erro = erro

    raise ValueError("Falha na conexão com o servidor da imagem.") from ultimo_erro


def baixar_imagem(fonte: str, limite_bytes: int) -> bytes:
    for _ in range(LIMITE_REDIRECIONAMENTOS + 1):
        resultado = _baixar_uma_url(fonte, limite_bytes)
        if isinstance(resultado, bytes):
            return resultado
        fonte = resultado
    raise ValueError("A URL retornou redirecionamentos demais.")
