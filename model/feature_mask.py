from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from model.feature_extractor import FeatureExtractor
from model.mapping import Mapping


class FeatureMaskNet(nn.Module):
    def __init__(
        self,
        source_bands: int,
        target_bands: int,
        mapped_bands: int = 100,
        dim: int = 128,
        scale: float = 10.0,
        use_dyt: bool = True,
        spatial_dropout: float = 0.5,
    ):
        super().__init__()
        self.source_map = Mapping(source_bands, mapped_bands)
        self.target_map = Mapping(target_bands, mapped_bands)
        self.feature_extractor = FeatureExtractor(
            mapped_bands, dim, use_dyt=use_dyt,
            spatial_dropout=spatial_dropout,
        )
        self.scale = scale

    def encode(self, x: torch.Tensor, domain: str) -> torch.Tensor:
        mapping = self.source_map if domain == "source" else self.target_map
        return self.feature_extractor(mapping(x), domain)

    def encode_parts(self, x: torch.Tensor, domain: str) -> tuple[torch.Tensor, torch.Tensor]:
        mapping = self.source_map if domain == "source" else self.target_map
        return self.feature_extractor.forward_parts(mapping(x), domain)

    def logits(
        self, support: torch.Tensor, support_y: torch.Tensor, query: torch.Tensor, ways: int
    ):
        prototypes = torch.stack([support[support_y == c].mean(0) for c in range(ways)])
        return self.scale * F.normalize(query, dim=-1) @ F.normalize(prototypes, dim=-1).T

    def evidence_masks(
        self, support: torch.Tensor, support_y: torch.Tensor, ways: int, fraction: float = 0.25
    ) -> torch.Tensor:
        with torch.no_grad():
            prototypes = torch.stack([support[support_y == c].mean(0) for c in range(ways)])
            within = torch.stack(
                [(support[support_y == c] - prototypes[c]).square().mean(0) for c in range(ways)]
            )
            distances = (prototypes[:, None] - prototypes[None, :]).square()
            other = ~torch.eye(ways, device=support.device, dtype=torch.bool)
            between = distances.masked_fill(~other[:, :, None], float("inf")).min(1).values
            reliability = between / (within + 0.25 * within.mean(0, keepdim=True) + 0.0001)
            count = max(1, min(support.shape[-1] - 1, round(fraction * support.shape[-1])))
            masks = torch.zeros_like(reliability)
            masks.scatter_(1, reliability.topk(count, dim=1).indices, 1.0)
            return masks

    def branch_evidence_logits(
        self,
        support_parts: tuple[torch.Tensor, torch.Tensor],
        support_y: torch.Tensor,
        query_parts: tuple[torch.Tensor, torch.Tensor],
        ways: int,
    ) -> torch.Tensor:
        spectral_s, spatial_s = support_parts
        spectral_q, spatial_q = query_parts
        spectral_p = torch.stack([spectral_s[support_y == c].mean(0) for c in range(ways)])
        spatial_p = torch.stack([spatial_s[support_y == c].mean(0) for c in range(ways)])
        spectral_mask = torch.ones_like(spectral_p)
        spatial_mask = self.evidence_masks(spatial_s, support_y, ways)

        def fused_scores(spectral_keep: torch.Tensor, spatial_keep: torch.Tensor) -> torch.Tensor:
            prototypes = 0.5 * (spectral_p * spectral_keep + spatial_p * spatial_keep)
            queries = 0.5 * (
                spectral_q[:, None, :] * spectral_keep[None, :, :]
                + spatial_q[:, None, :] * spatial_keep[None, :, :]
            )
            prototypes = F.normalize(prototypes, dim=-1)
            queries = F.normalize(queries, dim=-1)
            return (queries * prototypes[None, :, :]).sum(-1)

        evidence_score = fused_scores(spectral_mask, spatial_mask)
        non_evidence_score = fused_scores(spectral_mask, 1.0 - spatial_mask)
        return self.scale * (evidence_score - non_evidence_score)

    def spatial_evidence_contrastive_views(
        self,
        support_parts: tuple[torch.Tensor, torch.Tensor],
        support_y: torch.Tensor,
        query_parts: tuple[torch.Tensor, torch.Tensor],
        query_y: torch.Tensor,
        ways: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spectral_s, spatial_s = support_parts
        spectral_q, spatial_q = query_parts
        masks = self.evidence_masks(spatial_s, support_y, ways)
        masked_s = 0.5 * (spectral_s + spatial_s * masks[support_y])
        masked_q = 0.5 * (spectral_q + spatial_q * masks[query_y])
        full_s = 0.5 * (spectral_s + spatial_s)
        full_q = 0.5 * (spectral_q + spatial_q)
        labels = torch.cat((support_y, query_y))
        return (torch.cat((full_s, full_q)), torch.cat((masked_s, masked_q)), labels)
