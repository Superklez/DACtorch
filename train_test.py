import torch


def dac_loss(
    outputs: torch.tensor,
    u_lambda: float,
    l_lambda: float,
    eps: float = 1e-16,
) -> torch.tensor:
    corr = torch.matmul(outputs, outputs.T)

    full_mask = (corr >= u_lambda) | (corr < l_lambda)
    pos_mask = (corr >= u_lambda).type(torch.get_default_dtype())
    neg_mask = (corr < l_lambda).type(torch.get_default_dtype())

    if torch.all(~full_mask):
        return None

    pos_corr = torch.clip(corr, min=eps)
    neg_corr = torch.clip(1-corr, min=eps)

    loss = -pos_mask * torch.log(pos_corr) - neg_mask * torch.log(neg_corr)
    loss = torch.masked_select(loss, full_mask)
    loss = torch.mean(loss)

    return loss


def train_model(
    model: object,
    optimizer: object,
    data_loader: object,
    method: str = 'original',
    eta: float = 0.009,
    num_epochs: int = 100,
) -> object:
    if not isinstance(method, str) or method not in ['original', 'modified']:
        raise ValueError("method must be in ['original', 'modified']")

    training = model.training
    device = torch.get_default_device()

    with torch.set_grad_enabled(True):
        model.train()
        if method == 'original':
            lamda = 0
            u_lambda = 0.95 - lamda
            l_lambda = 0.455 + 0.1 * lamda

            while u_lambda > l_lambda:
                for _, inputs in enumerate(data_loader, start=1):
                    # Please edit the above line if you have labels or not
                    inputs = inputs.to(device)

                    optimizer.zero_grad()
                    outputs = model(inputs)

                    loss = dac_loss(outputs, u_lambda, l_lambda)
                    if loss is None:
                        continue

                    loss.backward()
                    optimizer.step()

                lamda -= eta * -1.1
                u_lambda = 0.95 - lamda
                l_lambda = 0.455 + 0.1 * lamda

        elif method == 'modified':
            thresh = 0.95
            step = (0.95 - 0.5) / (num_epochs - 1)

            for _ in range(1, num_epochs+1):
                for _, inputs in enumerate(data_loader, start=1):
                    # Please edit the above line if you have labels or not
                    inputs = inputs.to(device)

                    optimizer.zero_grad()
                    outputs = model(inputs)

                    loss = dac_loss(outputs, thresh, thresh)
                    if loss is None:
                        continue

                    loss.backward()
                    optimizer.step()

                thresh -= step

    if not training:
        model.eval()

    return model


def get_predictions(model: object, data_loader: object) -> torch.tensor:
    training = model.training
    device = torch.get_default_device()

    with torch.no_grad():
        model.eval()
        predictions = []

        for _, inputs in enumerate(data_loader, start=1):
            inputs = inputs.to(device)
            outputs = model(inputs).detach()
            labels = torch.argmax(outputs, dim=1)
            predictions.append(labels)

        predictions = torch.concatenate(predictions)

    if training:
        model.train()

    return predictions
