class FrameworkRegistry(dict):
    def register(self, name):
        def register_class(policy):
            if name in self:
                raise ValueError(f'Duplicate policy: {name}')
            self[name] = policy
            return policy
        return register_class


FRAMEWORK_REGISTRY = FrameworkRegistry()


def trainable_parameters(model):
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
