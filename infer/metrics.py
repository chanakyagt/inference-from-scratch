def request_metrics(start, token_times, end):
    ttft = [times[0] - start for times in token_times if times]
    tpot = [(times[-1] - times[0]) / (len(times) - 1) for times in token_times if len(times) > 1]
    n_tokens = sum(len(times) for times in token_times)
    return {"ttft": ttft, "tpot": tpot, "throughput": n_tokens / (end - start) if end > start else 0.0}
